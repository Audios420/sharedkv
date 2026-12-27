#include "sharedkv.h"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <stdexcept>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

namespace skv {
static void check(bool ok, const std::string & msg) { if (!ok) throw std::runtime_error("sharedkv: " + msg); }

// ---- GGUF v2/v3 reader (little endian; F32 and F16 tensors) ----
namespace {
struct Cursor {
    const uint8_t * p, * end;
    template <class T> T get() {
        check(size_t(end - p) >= sizeof(T), "truncated GGUF");
        T v; memcpy(&v, p, sizeof(T)); p += sizeof(T); return v;
    }
    std::string s() {
        const uint64_t n = get<uint64_t>();
        check(n <= size_t(end - p), "truncated GGUF string");
        std::string r((const char *) p, n); p += n; return r;
    }
    double number(uint32_t t) {
        switch (t) {
            case 0: case 7: return get<uint8_t>();
            case 1: return get<int8_t>();   case 2: return get<uint16_t>(); case 3: return get<int16_t>();
            case 4: return get<uint32_t>(); case 5: return get<int32_t>();  case 6: return get<float>();
            case 10: return double(get<uint64_t>()); case 11: return double(get<int64_t>());
            case 12: return get<double>();
        }
        check(false, "unsupported GGUF value type"); return 0;
    }
};
}

Gguf::Gguf(const std::string & path) {
    const int fd = open(path.c_str(), O_RDONLY);
    check(fd >= 0, "cannot open " + path);
    struct stat st;
    if (fstat(fd, &st) != 0 || st.st_size < 24) { close(fd); check(false, "not a GGUF file: " + path); }
    size_ = size_t(st.st_size);
    map_ = mmap(nullptr, size_, PROT_READ, MAP_PRIVATE, fd, 0);
    close(fd);
    if (map_ == MAP_FAILED) { map_ = nullptr; check(false, "mmap failed"); }
    try {
        const uint8_t * base = (const uint8_t *) map_;
        Cursor c { base, base + size_ };
        check(c.get<uint32_t>() == 0x46554747u, "not a GGUF file: " + path);
        const uint32_t ver = c.get<uint32_t>();
        check(ver == 2 || ver == 3, "unsupported GGUF version");
        const uint64_t nt = c.get<uint64_t>(), nkv = c.get<uint64_t>();
        for (uint64_t i = 0; i < nkv; ++i) {
            const std::string key = c.s();
            const uint32_t t = c.get<uint32_t>();
            if (t == 8) str[key] = c.s();
            else if (t == 9) {
                const uint32_t et = c.get<uint32_t>();
                const uint64_t n = c.get<uint64_t>();
                if (et == 8) { for (uint64_t j = 0; j < n; ++j) c.s(); }
                else { auto & a = arr[key]; for (uint64_t j = 0; j < n; ++j) a.push_back(c.number(et)); }
            } else num[key] = c.number(t);
        }
        std::vector<std::pair<std::string, uint64_t>> offs;
        for (uint64_t i = 0; i < nt; ++i) {
            const std::string name = c.s();
            Tensor T;
            const uint32_t nd = c.get<uint32_t>();
            check(nd <= 4, "bad tensor rank");
            uint64_t n = 1;
            for (uint32_t k = 0; k < nd; ++k) {
                T.ne.push_back(c.get<uint64_t>());
                check(T.ne.back() > 0 && T.ne.back() <= size_ && n <= size_ / T.ne.back(), "bad tensor shape");
                n *= T.ne.back();
            }
            T.type = c.get<uint32_t>();
            const uint64_t off = c.get<uint64_t>();
            check(T.type <= 1, "tensor " + name + " is not F32 or F16");
            T.bytes = n * (T.type == 0 ? 4 : 2);
            tensors[name] = T;
            offs.push_back({ name, off });
        }
        const size_t al = num.count("general.alignment") ? size_t(num["general.alignment"]) : 32;
        check(al > 0, "bad alignment");
        const size_t start = (size_t(c.p - base) + al - 1) / al * al;
        for (auto & o : offs) {
            Tensor & T = tensors[o.first];
            check(start <= size_ && o.second <= size_ - start && T.bytes <= size_ - start - o.second, "tensor data out of range");
            T.data = base + start + o.second;
        }
    } catch (...) { munmap(map_, size_); map_ = nullptr; throw; }
}
Gguf::~Gguf() { if (map_) munmap(map_, size_); }

// ---- codec ----
Codec::Codec(const std::string & path, Device & dev) {
    Gguf f(path);
    check(f.str["general.architecture"] == "skv-codec", path + " is a GGUF file but not a sharedkv codec");
    auto U = [&](const char * k) { check(f.num.count(k), std::string("missing key ") + k); return uint(f.num[k]); };
    check(U("skv.version") == 1, "unsupported codec version");
    SkvParams & b = base;
    b.nq = U("skv.n_head"); b.hkv = U("skv.n_head_kv"); b.d = U("skv.head_dim");
    b.r = U("skv.code_width"); b.g = U("skv.global_width"); b.rl = U("skv.layer_width");
    b.rh = U("skv.rope_pairs"); b.split = U("skv.rope_split"); b.kq = float(f.num["skv.kq_scale"]);
    pos_limit = U("skv.position_limit");
    check(b.hkv && b.nq % b.hkv == 0, "query heads must be a multiple of KV heads");
    check(b.r && b.r % 64 == 0 && b.g % 64 == 0 && b.rl % 64 == 0, "widths must be multiples of 64");
    check(b.g < b.rl && b.rl <= b.r, "need global < layer width <= code width");
    check(b.rh <= 256 && 2 * b.rh <= b.d && b.d <= 1024, "unsupported head or rotary size");
    b.grp = b.nq / b.hkv;
    auto load = [&](const std::string & n, uint32_t type, size_t count) {
        auto it = f.tensors.find(n);
        check(it != f.tensors.end(), "missing tensor " + n);
        check(it->second.type == type && it->second.bytes == count * (type == 0 ? 4 : 2), "wrong shape or type: " + n);
        bytes += it->second.bytes;
        return dev.alloc(it->second.bytes, it->second.data);
    };
    { BufferP t = load("rope_freq", 0, b.rh); const float * w = (const float *) t->ptr; freq.assign(w, w + b.rh); }
    bias = load("bias", 0, b.r);
    const auto & ids = f.arr["skv.layers"]; const auto & sec = f.arr["skv.sectors"];
    check(!ids.empty() && ids.size() == sec.size(), "bad layer list");
    const size_t H = b.hkv, D = H * b.d;
    for (size_t i = 0; i < ids.size(); ++i) {
        const std::string p = "layer." + std::to_string(i) + ".";
        Layer L;
        L.model_layer = int(ids[i]); L.s = uint(sec[i]);
        check(L.s % 64 == 0 && L.s >= b.g && L.s < b.r, "bad sector start");
        L.WK = load(p + "wk", 1, D * b.rl); L.sK = load(p + "wk_scale", 0, H);
        L.WV = load(p + "wv", 1, D * b.rl); L.sV = load(p + "wv_scale", 0, H);
        L.E  = load(p + "enc", 1, 2 * D * b.rl); L.sE = load(p + "enc_scale", 0, 2 * H);
        L.cK = load(p + "ck", 0, D); L.cV = load(p + "cv", 0, D); L.mu = load(p + "mu", 0, D);
        layers.push_back(L);
    }
}

// ---- cache ----
static void fill_cs(float * out, const std::vector<double> & w, double pos) {
    for (size_t j = 0; j < w.size(); ++j) { out[2*j] = float(cos(pos * w[j])); out[2*j+1] = float(sin(pos * w[j])); }
}

Cache::Cache(Codec & c, Device & dev, uint max_tokens, uint pos0)
        : c_(c), dev_(dev), cap_((max_tokens + 63) / 64 * 64), pos0_(pos0) {
    check(max_tokens > 0, "cache size must be positive");
    const SkvParams & b = c.base;
    const size_t nt = cap_ / 64, nc = (cap_ + kChunk - 1) / kChunk, F = sizeof(float);
    const size_t rh = std::max<uint>(b.rh, 1), D = size_t(b.hkv) * b.d;
    Z_   = dev.alloc(size_t(cap_) * b.r / 2);
    tcs_ = dev.alloc(nt * rh * 2 * F);  ocs_ = dev.alloc(64 * rh * 2 * F);
    for (size_t t = 0; t < nt; ++t) fill_cs((float *) tcs_->ptr + t * 2 * b.rh, c.freq, double(pos0) + 64.0 * t);
    for (size_t t = 0; t < 64; ++t) fill_cs((float *) ocs_->ptr + t * 2 * b.rh, c.freq, double(t));
    q_   = dev.alloc(size_t(b.nq) * b.d * F);       out_ = dev.alloc(size_t(b.nq) * b.d * F);
    qt_  = dev.alloc(size_t(b.nq) * b.rl * F);      u_   = dev.alloc(size_t(b.nq) * b.rl * F);
    off_ = dev.alloc(b.nq * F);                     ab_  = dev.alloc(b.nq * rh * 2 * F);
    sc_  = dev.alloc(size_t(b.nq) * cap_ * F);      lse_ = dev.alloc(b.nq * nt * 2 * F);
    nrm_ = dev.alloc(b.nq * 4 * F);                 part_ = dev.alloc(b.nq * nc * b.rl * F);
    xk_  = dev.alloc(kMaxExact * D * 2);            xv_  = dev.alloc(kMaxExact * D * 2);
    xs_  = dev.alloc(size_t(b.nq) * kMaxExact * F);
}

void Cache::append(const f16 * k, const f16 * v, uint n) {
    check(n > 0 && n <= cap_ - S_, "cache is full");
    check(c_.pos_limit == 0 || pos0_ + S_ + n <= c_.pos_limit, "position is past the codec's calibrated range");
    const SkvParams & b = c_.base;
    const size_t D = size_t(b.hkv) * b.d, total = n;
    for (uint done = 0; done < n; ) {
        SkvParams p = b;
        p.n = std::min(n - done, kMaxEncode); p.row0 = S_ + done;
        BufferP pcs = dev_.alloc(p.n * std::max<size_t>(b.rh, 1) * 8), h = dev_.alloc(size_t(p.n) * b.r * 4);
        memset(h->ptr, 0, h->size);
        for (uint t = 0; t < p.n; ++t) fill_cs((float *) pcs->ptr + t * 2 * b.rh, c_.freq, double(pos0_) + p.row0 + t);
        std::vector<BufferP> keep;                      // inputs must outlive the GPU work
        for (size_t l = 0; l < c_.layers.size(); ++l) {
            Codec::Layer & L = c_.layers[l];
            p.s = L.s;
            const size_t at = (l * total + done) * D, nb = p.n * D * 2;
            BufferP kb = dev_.alloc(nb, k + at), vb = dev_.alloc(nb, v + at), x = dev_.alloc(p.n * 2 * D * 4);
            keep.insert(keep.end(), { kb, vb, x });
            dev_.dispatch("skv_residual", { kb.get(), vb.get(), L.mu.get(), pcs.get(), x.get() }, p, uint(2 * D), p.n);
            dev_.dispatch("skv_encode", { x.get(), L.E.get(), L.sE.get(), h.get() }, p, p.rl, p.n);
        }
        dev_.dispatch("skv_pack", { h.get(), c_.bias.get(), Z_.get() }, p, p.r / 2, p.n);
        dev_.finish();
        done += p.n;
    }
    S_ += n;
}

void Cache::attend(uint layer, const float * q, const f16 * xk, const f16 * xv, uint nx, float * out) {
    check(layer < c_.layers.size(), "no such layer");
    check(nx <= kMaxExact, "too many exact tokens");
    check(S_ + nx > 0, "nothing to attend to");
    Codec::Layer & L = c_.layers[layer];
    SkvParams p = c_.base;
    const size_t D = size_t(p.hkv) * p.d;
    p.s = L.s; p.S = S_; p.nx = nx; p.pos0 = pos0_;
    p.ntiles = (S_ + 63) / 64; p.chunk = kChunk; p.nchunks = (S_ + kChunk - 1) / kChunk;
    memcpy(q_->ptr, q, size_t(p.nq) * p.d * 4);
    if (nx) { memcpy(xk_->ptr, xk, nx * D * 2); memcpy(xv_->ptr, xv, nx * D * 2); }
    if (S_) {
        dev_.dispatch("skv_project", { q_.get(), L.WK.get(), L.sK.get(), qt_.get() }, p, p.rl, p.nq);
        dev_.dispatch("skv_consts", { q_.get(), qt_.get(), L.cK.get(), L.mu.get(), off_.get(), ab_.get() }, p, p.nq);
        dev_.dispatch("skv_scores", { Z_.get(), qt_.get(), off_.get(), ab_.get(), tcs_.get(), ocs_.get(), sc_.get(), lse_.get() }, p, p.ntiles, p.nq);
    }
    if (nx) dev_.dispatch("skv_exact", { q_.get(), xk_.get(), xs_.get() }, p, nx, p.nq);
    dev_.dispatch("skv_merge", { lse_.get(), xs_.get(), nrm_.get() }, p, p.nq);
    if (S_) dev_.dispatch("skv_accum", { Z_.get(), sc_.get(), nrm_.get(), part_.get() }, p, p.rl / 64, p.nchunks, p.nq);
    dev_.dispatch("skv_reduce", { part_.get(), nrm_.get(), u_.get() }, p, p.rl, p.nq);
    dev_.dispatch("skv_output", { u_.get(), L.WV.get(), L.sV.get(), L.cV.get(), xs_.get(), xv_.get(), nrm_.get(), out_.get() }, p, p.d, p.nq);
    dev_.finish();
    memcpy(out, out_->ptr, size_t(p.nq) * p.d * 4);
}
} // namespace skv
