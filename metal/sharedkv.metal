// Attention over one shared 4-bit code per token, without rebuilding keys or values.
//
// Every kernel is barrier-free: one grid position writes only its own outputs. That lets
// tests/ run this exact file on a CPU through a small compatibility header.
//
// Code byte: low nibble = even coordinate, high nibble = odd coordinate.
// Nibble v in 0..15 stands for the odd integer 2v - 15.
// All width-rl vectors are stored [even coordinates | odd coordinates].

#ifndef SKV_CPU
#include <metal_stdlib>
using namespace metal;
#define SKV_F4(x) float4(x)
#endif

// First byte column of 32-byte block b of this layer's slice, with the ring wrap.
static inline uint skv_col(uint b, constant SkvParams & p) {
    uint c = b * 32;
    if (c < p.g / 2) return c;
    c = p.s / 2 + c - p.g / 2;
    return c >= p.r / 2 ? c - (p.r / 2 - p.g / 2) : c;
}

// ---- decode -------------------------------------------------------------------------

// Fold the key decoder into the query. grid = (rl, nq)
kernel void skv_project(
        device const float * q     [[buffer(0)]],   // [nq][d]
        device const half  * WK    [[buffer(1)]],   // [hkv][d][rl]
        device const float * sK    [[buffer(2)]],   // [hkv]
        device       float * qt    [[buffer(3)]],   // [nq][rl]
        constant SkvParams & p     [[buffer(4)]],
        uint2 gid [[thread_position_in_grid]]) {
    const uint c = gid.x, iq = gid.y, h = iq / p.grp;
    device const half * w = WK + h * p.d * p.rl + c;
    float acc = 0.0f;
    for (uint i = 0; i < p.d; ++i) acc += q[iq * p.d + i] * float(w[i * p.rl]);
    qt[iq * p.rl + c] = acc * sK[h];
}

// Per-query constants and the rotary mean coefficients. grid = nq
kernel void skv_consts(
        device const float  * q    [[buffer(0)]],
        device const float  * qt   [[buffer(1)]],
        device const float  * cK   [[buffer(2)]],   // [hkv][d], already scaled by kq
        device const float  * mu   [[buffer(3)]],   // [hkv][d], unrotated key mean
        device       float  * off  [[buffer(4)]],   // [nq]
        device       float2 * ab   [[buffer(5)]],   // [nq][rh]
        constant SkvParams  & p    [[buffer(6)]],
        uint iq [[thread_position_in_grid]]) {
    const uint h = iq / p.grp;
    device const float * qv = q  + iq * p.d;
    device const float * m  = mu + h  * p.d;
    float o = 0.0f, sum = 0.0f;
    for (uint c = 0; c < p.rl; ++c) sum += qt[iq * p.rl + c];
    for (uint i = 0; i < p.d; ++i) o += qv[i] * cK[h * p.d + i];
    for (uint i = 2 * p.rh; i < p.d; ++i) o += p.kq * qv[i] * m[i];   // unrotated dims
    off[iq] = o - 15.0f * sum;
    for (uint j = 0; j < p.rh; ++j) {
        const uint a = p.split ? j : 2 * j;
        const uint b = p.split ? j + p.rh : 2 * j + 1;
        ab[iq * p.rh + j] = p.kq * float2(qv[a] * m[a] + qv[b] * m[b],
                                          qv[b] * m[a] - qv[a] * m[b]);
    }
}

// Pass 1: scores of a 64-token tile plus its (max, sum of exp). grid = (ntiles, nq)
kernel void skv_scores(
        device const uchar  * Z    [[buffer(0)]],   // [S][r/2]
        device const float  * qt   [[buffer(1)]],
        device const float  * off  [[buffer(2)]],
        device const float2 * ab   [[buffer(3)]],
        device const float2 * tcs  [[buffer(4)]],   // [ntiles][rh] cos,sin at tile start
        device const float2 * ocs  [[buffer(5)]],   // [64][rh]     cos,sin at offset
        device       float  * sc   [[buffer(6)]],   // [nq][S]
        device       float2 * lse  [[buffer(7)]],   // [nq][ntiles]
        constant SkvParams  & p    [[buffer(8)]],
        uint2 gid [[thread_position_in_grid]]) {
    const uint tile = gid.x, iq = gid.y, half_rl = p.rl / 2, nb = p.rl / 64;
    const uint t0 = tile * 64, t1 = min(t0 + 64, p.S);
    float2 rot[256];                                // rh <= 256, checked by the host
    for (uint j = 0; j < p.rh; ++j) {
        const float2 c = tcs[tile * p.rh + j], k = ab[iq * p.rh + j];
        rot[j] = float2(k.x * c.x + k.y * c.y, k.y * c.x - k.x * c.y);
    }
    device const float * qe = qt + iq * p.rl;
    device const float * qo = qe + half_rl;
    float mx = -INFINITY;
    for (uint t = t0; t < t1; ++t) {
        device const uchar * row = Z + ulong(t) * (p.r / 2);
        float4 acc = 0.0f;
        for (uint b = 0; b < nb; ++b) {
            device const uchar4 * z = (device const uchar4 *)(row + skv_col(b, p));
            device const float4 * e = (device const float4 *)(qe + b * 32);
            device const float4 * o = (device const float4 *)(qo + b * 32);
            for (uint i = 0; i < 8; ++i) {
                const uchar4 v = z[i];
                acc += SKV_F4(v & uchar4(15)) * e[i] + SKV_F4(v >> uchar4(4)) * o[i];
            }
        }
        float s = 2.0f * (acc.x + acc.y + acc.z + acc.w) + off[iq];
        device const float2 * oc = ocs + (t - t0) * p.rh;
        for (uint j = 0; j < p.rh; ++j) s += rot[j].x * oc[j].x + rot[j].y * oc[j].y;
        sc[iq * p.S + t] = s;
        mx = max(mx, s);
    }
    float sum = 0.0f;
    for (uint t = t0; t < t1; ++t) sum += exp(sc[iq * p.S + t] - mx);
    lse[iq * p.ntiles + tile] = float2(mx, sum);
}

// Ordinary scores for the exact tokens. grid = (nx, nq)
kernel void skv_exact(
        device const float * q     [[buffer(0)]],
        device const half  * xk    [[buffer(1)]],   // [nx][hkv][d]
        device       float * xs    [[buffer(2)]],   // [nq][nx]
        constant SkvParams & p     [[buffer(3)]],
        uint2 gid [[thread_position_in_grid]]) {
    const uint x = gid.x, iq = gid.y;
    device const half  * k  = xk + (x * p.hkv + iq / p.grp) * p.d;
    device const float * qv = q + iq * p.d;
    float acc = 0.0f;
    for (uint i = 0; i < p.d; ++i) acc += qv[i] * float(k[i]);
    xs[iq * p.nx + x] = acc * p.kq;
}

// One softmax across coded and exact tokens. grid = nq
kernel void skv_merge(
        device const float2 * lse  [[buffer(0)]],
        device const float  * xs   [[buffer(1)]],
        device       float4 * nrm  [[buffer(2)]],   // (max, 1/Z, coded mass, 0)
        constant SkvParams  & p    [[buffer(3)]],
        uint iq [[thread_position_in_grid]]) {
    float m = -INFINITY;
    for (uint t = 0; t < p.ntiles; ++t) m = max(m, lse[iq * p.ntiles + t].x);
    for (uint x = 0; x < p.nx; ++x)     m = max(m, xs[iq * p.nx + x]);
    float zc = 0.0f, zx = 0.0f;
    for (uint t = 0; t < p.ntiles; ++t) {
        const float2 l = lse[iq * p.ntiles + t];
        zc += l.y * exp(l.x - m);
    }
    for (uint x = 0; x < p.nx; ++x) zx += exp(xs[iq * p.nx + x] - m);
    const float inv = 1.0f / (zc + zx);
    nrm[iq] = float4(m, inv, zc * inv, 0.0f);
}

// Pass 2: attention-weighted code sums. grid = (rl/64, nchunks, nq)
kernel void skv_accum(
        device const uchar  * Z    [[buffer(0)]],
        device const float  * sc   [[buffer(1)]],
        device const float4 * nrm  [[buffer(2)]],
        device       float  * part [[buffer(3)]],   // [nq][nchunks][rl]
        constant SkvParams  & p    [[buffer(4)]],
        uint3 gid [[thread_position_in_grid]]) {
    const uint b = gid.x, ch = gid.y, iq = gid.z;
    const uint t0 = ch * p.chunk, t1 = min(t0 + p.chunk, p.S), col = skv_col(b, p);
    float4 e[8], o[8];
    for (uint i = 0; i < 8; ++i) { e[i] = 0.0f; o[i] = 0.0f; }
    for (uint t = t0; t < t1; ++t) {
        const float w = exp(sc[iq * p.S + t] - nrm[iq].x) * nrm[iq].y;
        if (w == 0.0f) continue;                    // underflowed: contributes nothing
        device const uchar4 * z = (device const uchar4 *)(Z + ulong(t) * (p.r / 2) + col);
        for (uint i = 0; i < 8; ++i) {
            const uchar4 v = z[i];
            e[i] += w * SKV_F4(v & uchar4(15));
            o[i] += w * SKV_F4(v >> uchar4(4));
        }
    }
    device float * out = part + (iq * p.nchunks + ch) * p.rl + b * 32;
    device float4 * oe = (device float4 *)out;
    device float4 * oo = (device float4 *)(out + p.rl / 2);
    for (uint i = 0; i < 8; ++i) { oe[i] = e[i]; oo[i] = o[i]; }
}

// Sum chunks and undo the nibble offset. grid = (rl, nq)
kernel void skv_reduce(
        device const float  * part [[buffer(0)]],
        device const float4 * nrm  [[buffer(1)]],
        device       float  * u    [[buffer(2)]],   // [nq][rl]
        constant SkvParams  & p    [[buffer(3)]],
        uint2 gid [[thread_position_in_grid]]) {
    float acc = 0.0f;
    for (uint c = 0; c < p.nchunks; ++c) acc += part[(gid.y * p.nchunks + c) * p.rl + gid.x];
    u[gid.y * p.rl + gid.x] = 2.0f * acc - 15.0f * nrm[gid.y].z;
}

// Fold in the value decoder once and add the exact tokens. grid = (d, nq)
kernel void skv_output(
        device const float  * u    [[buffer(0)]],
        device const half   * WV   [[buffer(1)]],   // [hkv][d][rl]
        device const float  * sV   [[buffer(2)]],   // [hkv]
        device const float  * cV   [[buffer(3)]],   // [hkv][d]
        device const float  * xs   [[buffer(4)]],
        device const half   * xv   [[buffer(5)]],   // [nx][hkv][d]
        device const float4 * nrm  [[buffer(6)]],
        device       float  * out  [[buffer(7)]],   // [nq][d]
        constant SkvParams  & p    [[buffer(8)]],
        uint2 gid [[thread_position_in_grid]]) {
    const uint i = gid.x, iq = gid.y, h = iq / p.grp;
    device const half  * w  = WV + (h * p.d + i) * p.rl;
    device const float * uq = u + iq * p.rl;
    float acc = 0.0f;
    for (uint c = 0; c < p.rl; ++c) acc += uq[c] * float(w[c]);
    acc = acc * sV[h] + nrm[iq].z * cV[h * p.d + i];
    for (uint x = 0; x < p.nx; ++x)
        acc += exp(xs[iq * p.nx + x] - nrm[iq].x) * nrm[iq].y * float(xv[(x * p.hkv + h) * p.d + i]);
    out[iq * p.d + i] = acc;
}

// ---- encode -------------------------------------------------------------------------

// Remove the rotated key mean; append values. grid = (2*hkv*d, n)
kernel void skv_residual(
        device const half   * k    [[buffer(0)]],   // [n][hkv][d]
        device const half   * v    [[buffer(1)]],
        device const float  * mu   [[buffer(2)]],
        device const float2 * pcs  [[buffer(3)]],   // [n][rh] cos,sin at each position
        device       float  * x    [[buffer(4)]],   // [n][2*hkv*d]
        constant SkvParams  & p    [[buffer(5)]],
        uint2 gid [[thread_position_in_grid]]) {
    const uint i = gid.x, t = gid.y, D = p.hkv * p.d;
    float r;
    if (i >= D) {
        r = float(v[t * D + i - D]);
    } else {
        const uint e = i % p.d;
        device const float * m = mu + (i - e);
        float mean = m[e];
        if (e < 2 * p.rh) {
            const uint j  = p.split ? e % p.rh : e / 2;
            const bool hi = p.split ? e >= p.rh : (e & 1) != 0;
            const uint a  = p.split ? j : 2 * j, b = p.split ? j + p.rh : 2 * j + 1;
            const float2 c = pcs[t * p.rh + j];
            mean = hi ? m[a] * c.y + m[b] * c.x : m[a] * c.x - m[b] * c.y;
        }
        r = float(k[t * D + i]) - mean;
    }
    x[t * 2 * D + i] = r;
}

// Add one layer's contribution to the shared code. grid = (rl, n)
// Dispatch layers one after another: different layers write the same coordinates.
kernel void skv_encode(
        device const float * x     [[buffer(0)]],
        device const half  * E     [[buffer(1)]],   // [2*hkv*d][rl]
        device const float * sE    [[buffer(2)]],   // [2*hkv]
        device       float * hacc  [[buffer(3)]],   // [n][r]
        constant SkvParams & p     [[buffer(4)]],
        uint2 gid [[thread_position_in_grid]]) {
    const uint c = gid.x, t = gid.y, D2 = 2 * p.hkv * p.d, half_rl = p.rl / 2;
    const uint lc = c < half_rl ? c : c - half_rl;                 // byte within the slice
    const uint byte_col = skv_col(lc / 32, p) + lc % 32;
    float acc = 0.0f;
    for (uint b = 0; b < 2 * p.hkv; ++b) {
        float a = 0.0f;
        for (uint i = b * p.d; i < (b + 1) * p.d; ++i) a += x[t * D2 + i] * float(E[i * p.rl + c]);
        acc += a * sE[b];
    }
    hacc[t * p.r + 2 * byte_col + (c < half_rl ? 0 : 1)] += acc;
}

// Round to 4 bits and write the code rows. grid = (r/2, n)
kernel void skv_pack(
        device const float * hacc  [[buffer(0)]],
        device const float * bias  [[buffer(1)]],   // [r]
        device       uchar * Z     [[buffer(2)]],
        constant SkvParams & p     [[buffer(3)]],
        uint2 gid [[thread_position_in_grid]]) {
    const uint c = 2 * gid.x, t = gid.y;
    const float lo = clamp(rint((hacc[t * p.r + c]     + bias[c]     + 15.0f) * 0.5f), 0.0f, 15.0f);
    const float hi = clamp(rint((hacc[t * p.r + c + 1] + bias[c + 1] + 15.0f) * 0.5f), 0.0f, 15.0f);
    Z[ulong(p.row0 + t) * (p.r / 2) + gid.x] = uchar(uint(lo) | (uint(hi) << 4));
}
