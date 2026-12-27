// Runs metal/sharedkv.metal on a CPU, so the shader logic can be checked without a GPU.
#pragma once
#include "../src/sharedkv.h"
#include <cmath>
#include <cstring>
#include <stdexcept>
#include <utility>

namespace skv { namespace shim {
typedef unsigned char uchar; typedef unsigned long ulong; typedef _Float16 half;
template <class T, int N> struct Vec;
template <class T> struct Vec<T, 2> { T x, y; Vec() {} Vec(T a, T b) : x(a), y(b) {} };
template <class T> struct Vec<T, 3> { T x, y, z; };
template <class T> struct Vec<T, 4> { T x, y, z, w; Vec() {} Vec(T a) : x(a), y(a), z(a), w(a) {} Vec(T a, T b, T c, T d) : x(a), y(b), z(c), w(d) {} };
typedef Vec<float,2> float2; typedef Vec<float,4> float4; typedef Vec<uchar,4> uchar4;
typedef Vec<uint,2> uint2; typedef Vec<uint,3> uint3;
inline float2 operator*(float a, float2 b) { return float2(a*b.x, a*b.y); }
inline float4 operator*(float a, float4 b) { return float4(a*b.x, a*b.y, a*b.z, a*b.w); }
inline float4 operator*(float4 a, float4 b) { return float4(a.x*b.x, a.y*b.y, a.z*b.z, a.w*b.w); }
inline float4 operator+(float4 a, float4 b) { return float4(a.x+b.x, a.y+b.y, a.z+b.z, a.w+b.w); }
inline float4 & operator+=(float4 & a, float4 b) { a = a + b; return a; }
inline uchar4 operator&(uchar4 a, uchar4 b) { return uchar4(a.x&b.x, a.y&b.y, a.z&b.z, a.w&b.w); }
inline uchar4 operator>>(uchar4 a, uchar4 b) { return uchar4(a.x>>b.x, a.y>>b.y, a.z>>b.z, a.w>>b.w); }
inline float4 SKV_F4(uchar4 a) { return float4(a.x, a.y, a.z, a.w); }
inline uint  min(uint a, uint b) { return a < b ? a : b; }
inline float max(float a, float b) { return a > b ? a : b; }
inline float clamp(float v, float lo, float hi) { return v < lo ? lo : v > hi ? hi : v; }
inline float exp(float v) { return std::exp(v); }
inline float rint(float v) { return std::rint(v); }
#define SKV_CPU
#define kernel
#define device
#define constant const
#include "../metal/sharedkv.metal"
#undef kernel
#undef device
#undef constant

inline void grid(uint & g, uint x, uint, uint) { g = x; }
inline void grid(uint2 & g, uint x, uint y, uint) { g.x = x; g.y = y; }
inline void grid(uint3 & g, uint x, uint y, uint z) { g.x = x; g.y = y; g.z = z; }
template <class... P, class G, size_t... I>
void run(void (*f)(P*..., const SkvParams &, G), const std::vector<Buffer*> & b, const SkvParams & p, uint X, uint Y, uint Z, std::index_sequence<I...>) {
    #pragma omp parallel for collapse(3)
    for (uint z = 0; z < Z; ++z) for (uint y = 0; y < Y; ++y) for (uint x = 0; x < X; ++x) { G g; grid(g, x, y, z); f((P*) b[I]->ptr..., p, g); }
}
#define SKV_RUN(name, G, ...) if (!strcmp(k, #name)) { check_n(k, b.size(), std::tuple_size<std::tuple<__VA_ARGS__>>::value); \
    run<__VA_ARGS__>(name, b, p, x, y, z, std::make_index_sequence<std::tuple_size<std::tuple<__VA_ARGS__>>::value>()); return; }

struct CpuBuffer : Buffer { std::vector<uint64_t> v; };
struct CpuDevice : Device {
    const char * name() const override { return "CPU (shader source compiled as C++)"; }
    BufferP alloc(size_t n, const void * init) override {
        auto r = std::make_shared<CpuBuffer>(); r->v.assign(n / 8 + 2, 0); r->ptr = r->v.data(); r->size = n;
        if (init) memcpy(r->ptr, init, n);
        return r;
    }
    static void check_n(const char * k, size_t a, size_t b) { if (a != b) throw std::runtime_error(std::string("argument count: ") + k); }
    void finish() override {}
    void dispatch(const char * k, const std::vector<Buffer *> & b, const SkvParams & p, uint x, uint y, uint z) override {
        typedef const float cf; typedef const half ch; typedef const float2 c2; typedef const float4 c4; typedef const uchar cu;
        SKV_RUN(skv_project, uint2, cf, ch, cf, float)
        SKV_RUN(skv_consts, uint, cf, cf, cf, cf, float, float2)
        SKV_RUN(skv_scores, uint2, cu, cf, cf, c2, c2, c2, float, float2)
        SKV_RUN(skv_exact, uint2, cf, ch, float)
        SKV_RUN(skv_merge, uint, c2, cf, float4)
        SKV_RUN(skv_accum, uint3, cu, cf, c4, float)
        SKV_RUN(skv_reduce, uint2, cf, c4, float)
        SKV_RUN(skv_output, uint2, cf, ch, cf, cf, cf, ch, c4, float)
        SKV_RUN(skv_residual, uint2, ch, ch, cf, c2, float)
        SKV_RUN(skv_encode, uint2, cf, ch, cf, float)
        SKV_RUN(skv_pack, uint2, cf, cf, uchar)
        throw std::runtime_error(std::string("unknown kernel ") + k);
    }
};
} }
