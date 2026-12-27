// Records queries, keys and values (after rotary embedding) from any GGUF model llama.cpp can
// run, so fit_codec.py can build a codec for it.
//   skv-capture model.gguf text.txt out.gguf [tokens=16384] [chunk=2048] [max_position=36864]
#include "ggml-backend.h"
#include "ggml.h"
#include "gguf.h"
#include "llama.h"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <sstream>
#include <string>
#include <vector>

struct Grab { int64_t ne[3]; std::vector<ggml_fp16_t> data; };
struct State { std::map<std::string, Grab> batch; bool failed = false; };

static bool wanted(const char * n) {
    return !strncmp(n, "Qcur-", 5) || !strncmp(n, "Kcur-", 5) || !strncmp(n, "Vcur-", 5);
}
static bool on_eval(ggml_tensor * t, bool ask, void * ud) {
    if (!wanted(t->name)) return !ask;
    if (ask) return true;
    // Some models reuse the name for earlier stages. The last one, after rotation, wins.
    State & s = *(State *) ud;
    if (ggml_n_dims(t) < 3 && t->ne[2] == 1 && t->ne[1] > 1) {
        // 2D stage [head_dim*heads, tokens]: skipped, a 3D version follows
        if (!s.batch.count(t->name)) return true;
    }
    if (!ggml_is_contiguous(t) || (t->type != GGML_TYPE_F32 && t->type != GGML_TYPE_F16)) return true;
    Grab g; for (int i = 0; i < 3; ++i) g.ne[i] = t->ne[i];
    const size_t n = size_t(ggml_nelements(t));
    g.data.resize(n);
    if (t->type == GGML_TYPE_F16) ggml_backend_tensor_get(t, g.data.data(), 0, n * 2);
    else {
        std::vector<float> f(n);
        ggml_backend_tensor_get(t, f.data(), 0, n * 4);
        ggml_fp32_to_fp16_row(f.data(), g.data.data(), int64_t(n));
    }
    s.batch[t->name] = std::move(g);
    return true;
}
static int die(const std::string & m) { fprintf(stderr, "skv-capture: %s\n", m.c_str()); return 1; }

int main(int argc, char ** argv) {
    if (argc < 4) return die("usage: skv-capture model.gguf text.txt out.gguf [tokens] [chunk] [max_position]");
    const int want = argc > 4 ? atoi(argv[4]) : 16384, chunk = argc > 5 ? atoi(argv[5]) : 2048, maxpos = argc > 6 ? atoi(argv[6]) : 36864;
    if (chunk < 16 || want < chunk || maxpos < chunk) return die("need tokens >= chunk >= 16 and max_position >= chunk");
    std::ifstream in(argv[2]); std::stringstream ss; ss << in.rdbuf(); const std::string text = ss.str();
    if (text.empty()) return die(std::string("no text in ") + argv[2]);

    llama_backend_init();
    llama_model * model = llama_model_load_from_file(argv[1], llama_model_default_params());
    if (!model) return die("cannot load model");
    const llama_vocab * vocab = llama_model_get_vocab(model);
    std::vector<llama_token> tok(text.size() + 16);
    const int nt = llama_tokenize(vocab, text.data(), int(text.size()), tok.data(), int(tok.size()), true, false);
    const int chunks = std::min(want, nt) / chunk;
    if (chunks < 2) return die("text gives " + std::to_string(nt) + " tokens; need at least two chunks");

    State st;
    llama_context_params cp = llama_context_default_params();
    cp.n_ctx = chunk; cp.n_batch = chunk; cp.n_ubatch = chunk;
    cp.cb_eval = on_eval; cp.cb_eval_user_data = &st;
    llama_context * ctx = llama_init_from_model(model, cp);
    if (!ctx) return die("cannot create context");

    std::map<std::string, Grab> all; std::vector<int32_t> pos;
    for (int c = 0; c < chunks; ++c) {
        llama_memory_clear(llama_get_memory(ctx), true);
        st.batch.clear();
        const int start = int(int64_t(maxpos - chunk) * c / (chunks - 1));     // spread over the position range
        llama_batch b = llama_batch_init(chunk, 0, 1);
        b.n_tokens = chunk;
        for (int i = 0; i < chunk; ++i) {
            b.token[i] = tok[size_t(c) * chunk + i]; b.pos[i] = start + i; b.n_seq_id[i] = 1; b.seq_id[i][0] = 0;
            b.logits[i] = 1;             // keeps every token in the last layer's graph
            pos.push_back(start + i);
        }
        const int rc = llama_decode(ctx, b);
        llama_batch_free(b);
        if (rc != 0) return die("decode failed");
        for (auto & kv : st.batch) {
            if (kv.second.ne[2] != chunk) return die("unexpected shape for " + kv.first);
            Grab & a = all[kv.first];
            if (c == 0) memcpy(a.ne, kv.second.ne, sizeof a.ne);
            a.data.insert(a.data.end(), kv.second.data.begin(), kv.second.data.end());
        }
        fprintf(stderr, "chunk %d/%d\n", c + 1, chunks);
    }

    std::vector<int32_t> layers; int64_t d = 0, nq = 0, hkv = 0;
    for (int l = 0; l < llama_model_n_layer(model); ++l) {
        const std::string s = std::to_string(l);
        auto q = all.find("Qcur-" + s), k = all.find("Kcur-" + s), v = all.find("Vcur-" + s);
        if (q == all.end() || k == all.end() || v == all.end()) continue;      // no ordinary KV cache here
        if (!d) { d = k->second.ne[0]; hkv = k->second.ne[1]; nq = q->second.ne[1]; }
        if (k->second.ne[0] != d || k->second.ne[1] != hkv || q->second.ne[0] != d || q->second.ne[1] != nq ||
            v->second.ne[0] != d || v->second.ne[1] != hkv)
            return die("layers have different head shapes; this model needs a different codec layout");
        layers.push_back(l);
    }
    if (layers.empty()) return die("found no Qcur/Kcur/Vcur tensors; this architecture is not supported");

    const int rt = llama_model_rope_type(model);
    gguf_context * g = gguf_init_empty();
    gguf_set_val_str(g, "general.architecture", "skv-capture");
    gguf_set_val_u32(g, "capture.rope_split", rt == LLAMA_ROPE_TYPE_NORM ? 0 : 1);
    gguf_set_val_u32(g, "capture.has_rope", rt == LLAMA_ROPE_TYPE_NONE ? 0 : 1);
    gguf_set_val_u32(g, "capture.chunk", chunk);
    gguf_set_val_u32(g, "capture.max_position", maxpos);
    gguf_set_arr_data(g, "capture.layers", GGUF_TYPE_INT32, layers.data(), layers.size());
    ggml_context * gc = ggml_init({ ggml_tensor_overhead() * (layers.size() * 3 + 2), nullptr, true });
    const int64_t T = int64_t(pos.size());
    ggml_tensor * tp = ggml_new_tensor_1d(gc, GGML_TYPE_I32, T);
    ggml_set_name(tp, "pos"); tp->data = pos.data(); gguf_add_tensor(g, tp);
    for (int l : layers) for (const char * n : { "Qcur-", "Kcur-", "Vcur-" }) {
        Grab & a = all[n + std::to_string(l)];
        ggml_tensor * t = ggml_new_tensor_3d(gc, GGML_TYPE_F16, a.ne[0], a.ne[1], T);
        ggml_set_name(t, (n + std::to_string(l)).c_str()); t->data = a.data.data(); gguf_add_tensor(g, t);
    }
    if (!gguf_write_to_file(g, argv[3], false)) return die("cannot write output");
    printf("%zu KV layers, %lld tokens, %lld query heads, %lld KV heads, head size %lld -> %s\n",
           layers.size(), (long long) T, (long long) nq, (long long) hkv, (long long) d, argv[3]);
    gguf_free(g); ggml_free(gc); llama_free(ctx); llama_model_free(model); llama_backend_free();
}
