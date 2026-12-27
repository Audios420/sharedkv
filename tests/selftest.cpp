// Checks a device against plain double-precision attention that DOES rebuild keys and values.
//   selftest codec.gguf [coded_tokens] [shader_dir]
#include "../src/sharedkv.h"
#ifndef SKV_METAL
#include "cpu_device.h"
#endif
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
using namespace skv;
typedef std::vector<double> V;

static double h2d(uint16_t b) { _Float16 h; memcpy(&h, &b, 2); return double(h); }
static uint16_t d2h(double v) { _Float16 h = (_Float16) v; uint16_t b; memcpy(&b, &h, 2); return b; }
static uint absolute(uint c, const SkvParams & p, uint s) { return c < p.g ? c : p.g + (s - p.g + c - p.g) % (p.r - p.g); }
static uint slot(uint c, uint rl) { return (c & 1) ? rl / 2 + c / 2 : c / 2; }
static void rotate(const double * m, double * o, const SkvParams & p, const V & w, double pos) {
    for (uint i = 0; i < p.d; ++i) o[i] = m[i];
    for (uint j = 0; j < p.rh; ++j) {
        const uint a = p.split ? j : 2*j, b = p.split ? j + p.rh : 2*j + 1;
        const double c = cos(pos * w[j]), s = sin(pos * w[j]);
        o[a] = m[a]*c - m[b]*s; o[b] = m[a]*s + m[b]*c;
    }
}

int main(int argc, char ** argv) try {
    if (argc < 2) { fprintf(stderr, "usage: selftest codec.gguf [coded_tokens] [shader_dir]\n"); return 2; }
    const uint S = argc > 2 ? uint(atoi(argv[2])) : 777, nx = 132, pos0 = 4;
#ifdef SKV_METAL
    std::unique_ptr<Device> dev = make_metal_device(argc > 3 ? argv[3] : "metal");
#else
    std::unique_ptr<Device> dev(new shim::CpuDevice);
#endif
    Codec c(argv[1], *dev);
    const SkvParams & b = c.base;
    const uint L = uint(c.layers.size()), D = b.hkv * b.d;
    printf("device: %s\ncodec: %u layers, %u B/token, %.1f MB\n", dev->name(), L, b.r / 2, c.bytes / 1e6);

    std::mt19937 rng(1); std::normal_distribution<double> N(0, 1);
    std::vector<f16> k(size_t(L) * S * D), v(k.size()), xk(nx * D), xv(nx * D);
    for (auto & x : k) x = d2h(N(rng));
    for (auto & x : v) x = d2h(N(rng));
    for (auto & x : xk) x = d2h(N(rng));
    for (auto & x : xv) x = d2h(N(rng));

    Cache cache(c, *dev, S, pos0);
    { // two calls, so appending at a non-zero row is covered
        const uint n1 = std::max(1u, S / 3), n2 = S - n1;
        std::vector<f16> k1, v1, k2, v2;
        for (uint l = 0; l < L; ++l) {
            auto at = [&](std::vector<f16> & s, uint t) { return s.begin() + (size_t(l) * S + t) * D; };
            k1.insert(k1.end(), at(k, 0), at(k, n1)); v1.insert(v1.end(), at(v, 0), at(v, n1));
            k2.insert(k2.end(), at(k, n1), at(k, n1) + size_t(n2) * D); v2.insert(v2.end(), at(v, n1), at(v, n1) + size_t(n2) * D);
        }
        cache.append(k1.data(), v1.data(), n1);
        if (n2) cache.append(k2.data(), v2.data(), n2);
    }

    // reference encode, on a sample of rows
    size_t bad = 0, seen = 0;
    const float * bias = (const float *) c.bias->ptr;
    for (uint t = 0; t < S; t += std::max(1u, S / 24)) {
        V h(b.r); for (uint i = 0; i < b.r; ++i) h[i] = bias[i];
        for (uint l = 0; l < L; ++l) {
            Codec::Layer & Y = c.layers[l];
            const f16 * E = (const f16 *) Y.E->ptr; const float * sE = (const float *) Y.sE->ptr, * mu = (const float *) Y.mu->ptr;
            V x(2 * D);
            for (uint q = 0; q < b.hkv; ++q) {
                V m(mu + q * b.d, mu + (q + 1) * b.d), r(b.d); rotate(m.data(), r.data(), b, c.freq, double(pos0) + t);
                for (uint i = 0; i < b.d; ++i) { x[q*b.d+i] = h2d(k[(size_t(l)*S+t)*D+q*b.d+i]) - r[i]; x[D+q*b.d+i] = h2d(v[(size_t(l)*S+t)*D+q*b.d+i]); }
            }
            for (uint i = 0; i < 2 * D; ++i) for (uint j = 0; j < b.rl; ++j)
                h[absolute(j, b, Y.s)] += x[i] * h2d(E[size_t(i) * b.rl + slot(j, b.rl)]) * sE[i / b.d];
        }
        for (uint i = 0; i < b.r; ++i) {
            const double f = (h[i] + 15) / 2; const int want = int(std::min(15.0, std::max(0.0, std::rint(f))));
            const uint8_t byte = cache.codes()[size_t(t) * b.r / 2 + i / 2]; const int got = (i & 1) ? byte >> 4 : byte & 15;
            const bool tie = std::fabs(f - std::floor(f) - 0.5) < 2e-3 * (1 + std::fabs(f));   // float vs double rounding
            ++seen; if (got != want && !tie) ++bad;
        }
    }
    printf("encode: %zu of %zu sampled codes differ\n", bad, seen);

    double worst = 0, ms = 0;
    const uint every = std::max(1u, L / 6); uint runs = 0;
    for (uint l = 0; l < L; l += every) for (int sharp = 0; sharp < 2; ++sharp) {
        Codec::Layer & Y = c.layers[l];
        std::vector<float> q(b.nq * b.d), out(q.size());
        for (auto & x : q) x = float(N(rng) * (sharp ? 6.0 : 0.3));
        const auto t0 = std::chrono::steady_clock::now();
        cache.attend(l, q.data(), xk.data(), xv.data(), nx, out.data());
        ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count(); ++runs;
        const f16 * WK = (const f16 *) Y.WK->ptr, * WV = (const f16 *) Y.WV->ptr;
        const float * sK = (const float *) Y.sK->ptr, * sV = (const float *) Y.sV->ptr, * cK = (const float *) Y.cK->ptr, * cV = (const float *) Y.cV->ptr, * mu = (const float *) Y.mu->ptr;
        const uint heads[2] = { 0, b.hkv - 1 };
        for (uint hi = 0; hi < (b.hkv > 1 ? 2u : 1u); ++hi) {
            const uint h = heads[hi], T = S + nx;
            V K(size_t(T) * b.d), W(K.size()), m(mu + h * b.d, mu + (h + 1) * b.d), wk(b.d * b.rl), wv(wk.size());
            for (uint i = 0; i < b.d; ++i) for (uint j = 0; j < b.rl; ++j) {
                const size_t at = (size_t(h) * b.d + i) * b.rl + slot(j, b.rl);
                wk[size_t(j)*b.d+i] = h2d(WK[at]) * sK[h]; wv[size_t(j)*b.d+i] = h2d(WV[at]) * sV[h];
            }
            for (uint t = 0; t < S; ++t) {
                double * Kt = &K[size_t(t)*b.d], * Vt = &W[size_t(t)*b.d]; V r(b.d);
                rotate(m.data(), r.data(), b, c.freq, double(pos0) + t);
                for (uint i = 0; i < b.d; ++i) { Kt[i] = cK[h*b.d+i] + b.kq * r[i]; Vt[i] = cV[h*b.d+i]; }
                for (uint j = 0; j < b.rl; ++j) {
                    const uint a = absolute(j, b, Y.s); const uint8_t by = cache.codes()[size_t(t)*b.r/2 + a/2];
                    const double z = 2.0 * ((a & 1) ? by >> 4 : by & 15) - 15;
                    for (uint i = 0; i < b.d; ++i) { Kt[i] += z * wk[size_t(j)*b.d+i]; Vt[i] += z * wv[size_t(j)*b.d+i]; }
                }
            }
            for (uint x = 0; x < nx; ++x) for (uint i = 0; i < b.d; ++i) {
                K[size_t(S+x)*b.d+i] = b.kq * h2d(xk[(x*b.hkv+h)*b.d+i]); W[size_t(S+x)*b.d+i] = h2d(xv[(x*b.hkv+h)*b.d+i]);
            }
            const uint iq = h * b.grp + b.grp - 1;
            V s(T); double mx = -1e300, Z = 0;
            for (uint t = 0; t < T; ++t) { for (uint i = 0; i < b.d; ++i) s[t] += q[iq*b.d+i] * K[size_t(t)*b.d+i]; mx = std::max(mx, s[t]); }
            for (auto & x : s) { x = exp(x - mx); Z += x; }
            double e = 0, n = 0;
            for (uint i = 0; i < b.d; ++i) {
                double o = 0; for (uint t = 0; t < T; ++t) o += s[t] / Z * W[size_t(t)*b.d+i];
                e += (o - out[iq*b.d+i]) * (o - out[iq*b.d+i]); n += o * o;
            }
            worst = std::max(worst, std::sqrt(e / n));
        }
    }
    printf("attention: worst relative error %.2e over %u calls, %.2f ms per layer at %u coded tokens\n", worst, runs, ms / runs, S);
    const bool ok = bad == 0 && worst < 2e-3;
    puts(ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
} catch (const std::exception & e) { fprintf(stderr, "%s\n", e.what()); return 1; }
