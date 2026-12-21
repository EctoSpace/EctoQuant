// EctoQuant Metal kernels (spec/FORMAT_SPEC.md sections 5 and 6).
// All math in float32. Weights are read in place from the mmap'd .ecqf / .hsos3.

#include <metal_stdlib>
using namespace metal;

// ------------------------------------------------------------------------------------------------
// Input rotation for one qlinear: x1 = x * s (Rademacher), x2 = blockwise Sylvester FWHT / sqrt(B),
// x3 = Butterfly plate B(theta) (optional). Also writes per-128-group sums of x3 (used to apply the
// asymmetric zero point once per group in the matvec).
// Grid: (in / B, n_tokens) threadgroups, B / 2 threads each. B <= 2048.
// ------------------------------------------------------------------------------------------------

struct RotParams {
    uint in_dim;
    uint block;
    uint n_stages;      // 0 means identity plate (skipped); up to 16 when cartridges are stacked
    uint group_size;    // 128
    uint strides[16];
    float inv_sqrt_block;
};

kernel void ecq_rotate(device const float* x       [[buffer(0)]],
                       device const uchar* signs   [[buffer(1)]],
                       device const float* theta   [[buffer(2)]],
                       device float* xr            [[buffer(3)]],
                       device float* xsum          [[buffer(4)]],
                       constant RotParams& p       [[buffer(5)]],
                       uint2 tgp                   [[threadgroup_position_in_grid]],
                       uint tid                    [[thread_index_in_threadgroup]],
                       uint2 ntg                  [[threads_per_threadgroup]])
{
    threadgroup float buf[2048];
    const uint nthr = ntg.x;
    const uint B = p.block;
    const uint blk = tgp.x;
    const uint tok = tgp.y;
    const uint base = blk * B;
    device const float* xin = x + (ulong)tok * p.in_dim;

    for (uint i = tid; i < B; i += nthr) {
        uint gi = base + i;
        float s = ((signs[gi >> 3] >> (gi & 7)) & 1) ? -1.0f : 1.0f;
        buf[i] = xin[gi] * s;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint h = 1; h < B; h <<= 1) {
        for (uint k = tid; k < B / 2; k += nthr) {
            uint i = (k / h) * (2 * h) + (k % h);
            uint j = i + h;
            float a = buf[i];
            float b = buf[j];
            buf[i] = a + b;
            buf[j] = a - b;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    for (uint i = tid; i < B; i += nthr) {
        buf[i] *= p.inv_sqrt_block;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint half_dim = p.in_dim / 2;
    for (uint s = 0; s < p.n_stages; ++s) {
        const uint t = p.strides[s];
        for (uint k = tid; k < B / 2; k += nthr) {
            uint u = k % t;
            uint i = (k / t) * (2 * t) + u;
            uint gi = base + i;
            uint g = gi / (2 * t);
            uint pidx = g * t + u;
            float th = theta[s * half_dim + pidx];
            float c = precise::cos(th);
            float sn = precise::sin(th);
            float a = buf[i];
            float b = buf[i + t];
            buf[i] = c * a - sn * b;
            buf[i + t] = sn * a + c * b;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    device float* xo = xr + (ulong)tok * p.in_dim;
    for (uint i = tid; i < B; i += nthr) {
        xo[base + i] = buf[i];
    }
    const uint gpb = B / p.group_size;
    const uint gpr = p.in_dim / p.group_size;
    for (uint g = tid; g < gpb; g += nthr) {
        float acc = 0.0f;
        for (uint i = 0; i < p.group_size; ++i) {
            acc += buf[g * p.group_size + i];
        }
        xsum[(ulong)tok * gpr + blk * gpb + g] = acc;
    }
}

// ------------------------------------------------------------------------------------------------
// Fused dequant + matvec: y[t][r] = sum_g scale[r][g] * dot(q[r][g], x3[t][g]) + zero[r][g] * xsum[t][g]
// which equals x3 @ deq(W_rot)^T with deq = q * scale + zero (asymmetric, group 128).
// One simdgroup per output row, ROWS_PER_TG rows per threadgroup. Grid: (ceil(out / ROWS_PER_TG), n_tokens).
// ------------------------------------------------------------------------------------------------

struct QmvParams {
    uint out_dim;
    uint in_dim;
    uint words_per_row;
    uint groups_per_row;
    uint accumulate;    // 1: y += result (residual add fused), 0: y = result
};

constant constexpr uint QMV_SIMDS = 8;

static inline float dot8_4bit(uint w, device const float4* xv) {
    float4 lo = float4(float(w & 0xFu), float((w >> 4) & 0xFu), float((w >> 8) & 0xFu), float((w >> 12) & 0xFu));
    float4 hi = float4(float((w >> 16) & 0xFu), float((w >> 20) & 0xFu), float((w >> 24) & 0xFu), float(w >> 28));
    return dot(lo, xv[0]) + dot(hi, xv[1]);
}

kernel void ecq_qmv4(device const uint4* qw        [[buffer(0)]],
                     device const half* scales     [[buffer(1)]],
                     device const half* zeros      [[buffer(2)]],
                     device const float* xr        [[buffer(3)]],
                     device const float* xsum      [[buffer(4)]],
                     device float* y               [[buffer(5)]],
                     constant QmvParams& p         [[buffer(6)]],
                     uint2 tgp                     [[threadgroup_position_in_grid]],
                     uint sg                       [[simdgroup_index_in_threadgroup]],
                     uint lane                     [[thread_index_in_simdgroup]])
{
    const uint row = tgp.x * QMV_SIMDS + sg;
    if (row >= p.out_dim) return;
    const uint tok = tgp.y;
    const uint chunks = p.in_dim / 32;
    device const uint4* wrow = qw + (ulong)row * (p.words_per_row / 4);
    device const float* x = xr + (ulong)tok * p.in_dim;
    device const half* srow = scales + (ulong)row * p.groups_per_row;
    float acc = 0.0f;
    for (uint c = lane; c < chunks; c += 32) {
        uint4 w = wrow[c];
        device const float4* xv = (device const float4*)(x + c * 32);
        float d = dot8_4bit(w.x, xv) + dot8_4bit(w.y, xv + 2) + dot8_4bit(w.z, xv + 4) + dot8_4bit(w.w, xv + 6);
        acc += float(srow[c >> 2]) * d;
    }
    device const half* zrow = zeros + (ulong)row * p.groups_per_row;
    device const float* xs = xsum + (ulong)tok * p.groups_per_row;
    for (uint g = lane; g < p.groups_per_row; g += 32) {
        acc += float(zrow[g]) * xs[g];
    }
    acc = simd_sum(acc);
    if (lane == 0) {
        ulong o = (ulong)tok * p.out_dim + row;
        y[o] = p.accumulate ? y[o] + acc : acc;
    }
}

static inline float dot32_3bit(uint w0, uint w1, uint w2, device const float* x) {
    float d = 0.0f;
    for (uint j = 0; j < 10; ++j) d += float((w0 >> (3 * j)) & 7u) * x[j];
    d += float((w0 >> 30) | ((w1 & 1u) << 2)) * x[10];
    for (uint j = 11; j < 21; ++j) d += float((w1 >> (3 * j - 32)) & 7u) * x[j];
    d += float((w1 >> 31) | ((w2 & 3u) << 1)) * x[21];
    for (uint j = 22; j < 32; ++j) d += float((w2 >> (3 * j - 64)) & 7u) * x[j];
    return d;
}

kernel void ecq_qmv3(device const uint* qw         [[buffer(0)]],
                     device const half* scales     [[buffer(1)]],
                     device const half* zeros      [[buffer(2)]],
                     device const float* xr        [[buffer(3)]],
                     device const float* xsum      [[buffer(4)]],
                     device float* y               [[buffer(5)]],
                     constant QmvParams& p         [[buffer(6)]],
                     uint2 tgp                     [[threadgroup_position_in_grid]],
                     uint sg                       [[simdgroup_index_in_threadgroup]],
                     uint lane                     [[thread_index_in_simdgroup]])
{
    const uint row = tgp.x * QMV_SIMDS + sg;
    if (row >= p.out_dim) return;
    const uint tok = tgp.y;
    const uint chunks = p.in_dim / 32;
    device const uint* wrow = qw + (ulong)row * p.words_per_row;
    device const float* x = xr + (ulong)tok * p.in_dim;
    device const half* srow = scales + (ulong)row * p.groups_per_row;
    float acc = 0.0f;
    for (uint c = lane; c < chunks; c += 32) {
        uint w0 = wrow[3 * c];
        uint w1 = wrow[3 * c + 1];
        uint w2 = wrow[3 * c + 2];
        acc += float(srow[c >> 2]) * dot32_3bit(w0, w1, w2, x + c * 32);
    }
    device const half* zrow = zeros + (ulong)row * p.groups_per_row;
    device const float* xs = xsum + (ulong)tok * p.groups_per_row;
    for (uint g = lane; g < p.groups_per_row; g += 32) {
        acc += float(zrow[g]) * xs[g];
    }
    acc = simd_sum(acc);
    if (lane == 0) {
        ulong o = (ulong)tok * p.out_dim + row;
        y[o] = p.accumulate ? y[o] + acc : acc;
    }
}

// ------------------------------------------------------------------------------------------------
// Token-tiled fused dequant matmul for prefill: each simdgroup decodes a weight chunk once and applies
// it to up to QMM_TT tokens. Grid: (ceil(out / QMV_SIMDS), ceil(n_tokens / QMM_TT)).
// ------------------------------------------------------------------------------------------------

constant constexpr uint QMM_TT = 8;

struct QmmParams {
    uint out_dim;
    uint in_dim;
    uint words_per_row;
    uint groups_per_row;
    uint accumulate;
    uint n_tokens;
};

static inline void unpack4(uint w, thread float* v) {
    for (uint k = 0; k < 8; ++k) v[k] = float((w >> (4 * k)) & 0xFu);
}

kernel void ecq_qmm4(device const uint4* qw        [[buffer(0)]],
                     device const half* scales     [[buffer(1)]],
                     device const half* zeros      [[buffer(2)]],
                     device const float* xr        [[buffer(3)]],
                     device const float* xsum      [[buffer(4)]],
                     device float* y               [[buffer(5)]],
                     constant QmmParams& p         [[buffer(6)]],
                     uint2 tgp                     [[threadgroup_position_in_grid]],
                     uint sg                       [[simdgroup_index_in_threadgroup]],
                     uint lane                     [[thread_index_in_simdgroup]])
{
    const uint row = tgp.x * QMV_SIMDS + sg;
    if (row >= p.out_dim) return;
    const uint t0 = tgp.y * QMM_TT;
    const uint nt = min(QMM_TT, p.n_tokens - t0);
    const uint chunks = p.in_dim / 32;
    device const uint4* wrow = qw + (ulong)row * (p.words_per_row / 4);
    device const half* srow = scales + (ulong)row * p.groups_per_row;
    float acc[QMM_TT];
    for (uint t = 0; t < QMM_TT; ++t) acc[t] = 0.0f;
    for (uint c = lane; c < chunks; c += 32) {
        uint4 w = wrow[c];
        float v[32];
        unpack4(w.x, v); unpack4(w.y, v + 8); unpack4(w.z, v + 16); unpack4(w.w, v + 24);
        const float sc = float(srow[c >> 2]);
#pragma unroll
        for (uint t = 0; t < QMM_TT; ++t) {
            if (t < nt) {
                device const float4* xv = (device const float4*)(xr + (ulong)(t0 + t) * p.in_dim + c * 32);
                float d = 0.0f;
#pragma unroll
                for (uint k = 0; k < 8; ++k) d += dot(float4(v[4 * k], v[4 * k + 1], v[4 * k + 2], v[4 * k + 3]), xv[k]);
                acc[t] += sc * d;
            }
        }
    }
    device const half* zrow = zeros + (ulong)row * p.groups_per_row;
#pragma unroll
    for (uint t = 0; t < QMM_TT; ++t) {
        if (t >= nt) continue;
        device const float* xs = xsum + (ulong)(t0 + t) * p.groups_per_row;
        float a = acc[t];
        for (uint g = lane; g < p.groups_per_row; g += 32) a += float(zrow[g]) * xs[g];
        a = simd_sum(a);
        if (lane == 0) {
            ulong o = (ulong)(t0 + t) * p.out_dim + row;
            y[o] = p.accumulate ? y[o] + a : a;
        }
    }
}

kernel void ecq_qmm3(device const uint* qw         [[buffer(0)]],
                     device const half* scales     [[buffer(1)]],
                     device const half* zeros      [[buffer(2)]],
                     device const float* xr        [[buffer(3)]],
                     device const float* xsum      [[buffer(4)]],
                     device float* y               [[buffer(5)]],
                     constant QmmParams& p         [[buffer(6)]],
                     uint2 tgp                     [[threadgroup_position_in_grid]],
                     uint sg                       [[simdgroup_index_in_threadgroup]],
                     uint lane                     [[thread_index_in_simdgroup]])
{
    const uint row = tgp.x * QMV_SIMDS + sg;
    if (row >= p.out_dim) return;
    const uint t0 = tgp.y * QMM_TT;
    const uint nt = min(QMM_TT, p.n_tokens - t0);
    const uint chunks = p.in_dim / 32;
    device const uint* wrow = qw + (ulong)row * p.words_per_row;
    device const half* srow = scales + (ulong)row * p.groups_per_row;
    float acc[QMM_TT];
    for (uint t = 0; t < QMM_TT; ++t) acc[t] = 0.0f;
    for (uint c = lane; c < chunks; c += 32) {
        uint w0 = wrow[3 * c], w1 = wrow[3 * c + 1], w2 = wrow[3 * c + 2];
        float v[32];
        for (uint j = 0; j < 10; ++j) v[j] = float((w0 >> (3 * j)) & 7u);
        v[10] = float((w0 >> 30) | ((w1 & 1u) << 2));
        for (uint j = 11; j < 21; ++j) v[j] = float((w1 >> (3 * j - 32)) & 7u);
        v[21] = float((w1 >> 31) | ((w2 & 3u) << 1));
        for (uint j = 22; j < 32; ++j) v[j] = float((w2 >> (3 * j - 64)) & 7u);
        const float sc = float(srow[c >> 2]);
#pragma unroll
        for (uint t = 0; t < QMM_TT; ++t) {
            if (t < nt) {
                device const float4* xv = (device const float4*)(xr + (ulong)(t0 + t) * p.in_dim + c * 32);
                float d = 0.0f;
#pragma unroll
                for (uint k = 0; k < 8; ++k) d += dot(float4(v[4 * k], v[4 * k + 1], v[4 * k + 2], v[4 * k + 3]), xv[k]);
                acc[t] += sc * d;
            }
        }
    }
    device const half* zrow = zeros + (ulong)row * p.groups_per_row;
#pragma unroll
    for (uint t = 0; t < QMM_TT; ++t) {
        if (t >= nt) continue;
        device const float* xs = xsum + (ulong)(t0 + t) * p.groups_per_row;
        float a = acc[t];
        for (uint g = lane; g < p.groups_per_row; g += 32) a += float(zrow[g]) * xs[g];
        a = simd_sum(a);
        if (lane == 0) {
            ulong o = (ulong)(t0 + t) * p.out_dim + row;
            y[o] = p.accumulate ? y[o] + a : a;
        }
    }
}

// ------------------------------------------------------------------------------------------------
// Model glue kernels (Qwen3.5 hybrid text model)
// ------------------------------------------------------------------------------------------------

static inline float bf16f(ushort u) { return as_type<float>(uint(u) << 16); }
static inline float silu_f(float x) { return x / (1.0f + precise::exp(-x)); }
static inline float sigmoid_f(float x) { return 1.0f / (1.0f + precise::exp(-x)); }

// Block reduction of one float across a threadgroup of up to 1024 threads (32 simdgroups).
static inline float tg_sum(float v, threadgroup float* red, uint tid, uint nthr) {
    v = simd_sum(v);
    const uint sg = tid / 32, lane = tid % 32, nsg = (nthr + 31) / 32;
    if (lane == 0) red[sg] = v;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float r = 0.0f;
    for (uint i = 0; i < nsg; ++i) r += red[i];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return r;
}

static inline float tg_max(float v, threadgroup float* red, uint tid, uint nthr) {
    v = simd_max(v);
    const uint sg = tid / 32, lane = tid % 32, nsg = (nthr + 31) / 32;
    if (lane == 0) red[sg] = v;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float r = -INFINITY;
    for (uint i = 0; i < nsg; ++i) r = max(r, red[i]);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return r;
}

// out[t][:] = weight_q[id] * weight_scale[id]. Grid: (ceil(D / 256), T), 256 threads.
kernel void ecq_embed(device const uint* ids        [[buffer(0)]],
                      device const char* wq         [[buffer(1)]],
                      device const half* ws         [[buffer(2)]],
                      device float* out             [[buffer(3)]],
                      constant uint& dim            [[buffer(4)]],
                      uint2 gid                     [[thread_position_in_grid]])
{
    if (gid.x >= dim) return;
    const uint id = ids[gid.y];
    out[(ulong)gid.y * dim + gid.x] = float(wq[(ulong)id * dim + gid.x]) * float(ws[id]);
}

struct NormParams {
    uint dim;
    uint in_stride;     // elements between consecutive rows of the input
    uint out_stride;
    uint plus_one;      // 1: x * (1 + w) (zero-centered), 0: x * w
    float eps;
    uint w_offset_rows; // unused (kept 0)
};

// RMSNorm over rows. Grid: (rows), threads min(dim, 1024).
kernel void ecq_rmsnorm(device const float* x       [[buffer(0)]],
                        device const ushort* w      [[buffer(1)]],
                        device float* out           [[buffer(2)]],
                        constant NormParams& p      [[buffer(3)]],
                        uint row                    [[threadgroup_position_in_grid]],
                        uint tid                    [[thread_index_in_threadgroup]],
                        uint nthr                   [[threads_per_threadgroup]])
{
    threadgroup float red[32];
    device const float* xr = x + (ulong)row * p.in_stride;
    float ss = 0.0f;
    for (uint i = tid; i < p.dim; i += nthr) ss += xr[i] * xr[i];
    ss = tg_sum(ss, red, tid, nthr);
    const float inv = precise::rsqrt(ss / float(p.dim) + p.eps);
    device float* o = out + (ulong)row * p.out_stride;
    for (uint i = tid; i < p.dim; i += nthr) {
        float wv = bf16f(w[i]);
        o[i] = xr[i] * inv * (p.plus_one ? 1.0f + wv : wv);
    }
}

// Gated RMSNorm (DeltaNet output): out = x / rms(x) * w * silu(z), rows of dim (head_v_dim).
kernel void ecq_rmsnorm_gated(device const float* x  [[buffer(0)]],
                              device const ushort* w [[buffer(1)]],
                              device const float* z  [[buffer(2)]],
                              device float* out      [[buffer(3)]],
                              constant NormParams& p [[buffer(4)]],
                              uint row               [[threadgroup_position_in_grid]],
                              uint tid               [[thread_index_in_threadgroup]],
                              uint nthr              [[threads_per_threadgroup]])
{
    threadgroup float red[32];
    device const float* xr = x + (ulong)row * p.dim;
    float ss = 0.0f;
    for (uint i = tid; i < p.dim; i += nthr) ss += xr[i] * xr[i];
    ss = tg_sum(ss, red, tid, nthr);
    const float inv = precise::rsqrt(ss / float(p.dim) + p.eps);
    for (uint i = tid; i < p.dim; i += nthr) {
        ulong o = (ulong)row * p.dim + i;
        out[o] = xr[i] * inv * bf16f(w[i]) * silu_f(z[o]);
    }
}

struct DenseParams {
    uint out_dim;
    uint in_dim;
    uint y_stride;
    uint y_offset;
};

// y[t][y_offset + r] = sum_c x[t][c] * W[r][c], W bf16 [out, in]. Grid: (ceil(out / 8), T), 256 threads.
kernel void ecq_dense_bf16(device const ushort* w    [[buffer(0)]],
                           device const float* x     [[buffer(1)]],
                           device float* y           [[buffer(2)]],
                           constant DenseParams& p   [[buffer(3)]],
                           uint2 tgp                 [[threadgroup_position_in_grid]],
                           uint sg                   [[simdgroup_index_in_threadgroup]],
                           uint lane                 [[thread_index_in_simdgroup]])
{
    const uint row = tgp.x * 8 + sg;
    if (row >= p.out_dim) return;
    device const ushort* wr = w + (ulong)row * p.in_dim;
    device const float* xr = x + (ulong)tgp.y * p.in_dim;
    float acc = 0.0f;
    for (uint c = lane; c < p.in_dim; c += 32) acc += bf16f(wr[c]) * xr[c];
    acc = simd_sum(acc);
    if (lane == 0) y[(ulong)tgp.y * p.y_stride + p.y_offset + row] = acc;
}

// Depthwise causal conv1d (kernel K) + SiLU over T tokens with a rolling state of K-1 previous inputs.
// state: [K-1][C], w: bf16 [C][K]. One thread per channel. Grid: ceil(C / 256) x 256 threads.
kernel void ecq_conv_silu(device const float* x      [[buffer(0)]],
                          device float* state        [[buffer(1)]],
                          device const ushort* w     [[buffer(2)]],
                          device float* out          [[buffer(3)]],
                          constant uint4& p          [[buffer(4)]],  // (C, T, K, 0)
                          uint c                     [[thread_position_in_grid]])
{
    const uint C = p.x, T = p.y, K = p.z;
    if (c >= C) return;
    float hist[8];
    for (uint j = 0; j + 1 < K; ++j) hist[j] = state[(ulong)j * C + c];
    float wk[8];
    for (uint j = 0; j < K; ++j) wk[j] = bf16f(w[(ulong)c * K + j]);
    for (uint t = 0; t < T; ++t) {
        float xt = x[(ulong)t * C + c];
        float acc = wk[K - 1] * xt;
        for (uint j = 0; j + 1 < K; ++j) acc += wk[j] * hist[j];
        out[(ulong)t * C + c] = silu_f(acc);
        for (uint j = 0; j + 2 < K; ++j) hist[j] = hist[j + 1];
        hist[K - 2] = xt;
    }
    for (uint j = 0; j + 1 < K; ++j) state[(ulong)j * C + c] = hist[j];
}

struct DeltaParams {
    uint T;
    uint n_k_heads;     // 16
    uint n_v_heads;     // 48
    uint dk;            // 128
    uint dv;            // 128
    uint conv_dim;      // 10240 (row stride of the conv output)
    uint ab_stride;     // row stride of the a|b buffer (2 * n_v_heads)
};

// Gated delta rule recurrence for one value head over T tokens.
// conv: [T][q(nk*dk) | k(nk*dk) | v(nv*dv)], ab: [T][a(nv) | b(nv)], S: [nv][dk][dv].
// Grid: n_v_heads threadgroups of dv threads (thread j owns value column j).
kernel void ecq_deltanet(device const float* conv    [[buffer(0)]],
                         device const float* ab      [[buffer(1)]],
                         device const ushort* A_log  [[buffer(2)]],
                         device const ushort* dt_b   [[buffer(3)]],
                         device float* S             [[buffer(4)]],
                         device float* out           [[buffer(5)]],
                         constant DeltaParams& p     [[buffer(6)]],
                         uint h                      [[threadgroup_position_in_grid]],
                         uint j                      [[thread_index_in_threadgroup]],
                         uint nthr                   [[threads_per_threadgroup]])
{
    threadgroup float qn[256];
    threadgroup float kn[256];
    threadgroup float red[32];
    const uint kh = h / (p.n_v_heads / p.n_k_heads);
    const uint kd = p.n_k_heads * p.dk;
    device float* Sh = S + (ulong)h * p.dk * p.dv;
    const float A = -precise::exp(bf16f(A_log[h]));
    const float dtb = bf16f(dt_b[h]);
    const float qscale = precise::rsqrt(float(p.dk));
    for (uint t = 0; t < p.T; ++t) {
        device const float* row = conv + (ulong)t * p.conv_dim;
        float qv = 0.0f, kv = 0.0f;
        for (uint i = j; i < p.dk; i += nthr) {
            qv = row[kh * p.dk + i];
            kv = row[kd + kh * p.dk + i];
            qn[i] = qv;
            kn[i] = kv;
        }
        float qss = 0.0f, kss = 0.0f;
        for (uint i = j; i < p.dk; i += nthr) { qss += qn[i] * qn[i]; kss += kn[i] * kn[i]; }
        qss = tg_sum(qss, red, j, nthr);
        kss = tg_sum(kss, red, j, nthr);
        const float qi = precise::rsqrt(qss + 1e-6f) * qscale;
        const float ki = precise::rsqrt(kss + 1e-6f);
        for (uint i = j; i < p.dk; i += nthr) { qn[i] *= qi; kn[i] *= ki; }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const float a = ab[(ulong)t * p.ab_stride + h] + dtb;
        const float sp = a > 20.0f ? a : precise::log(1.0f + precise::exp(a));
        const float decay = precise::exp(A * sp);
        const float beta = sigmoid_f(ab[(ulong)t * p.ab_stride + p.n_v_heads + h]);
        if (j < p.dv) {
            float mem = 0.0f;
            for (uint k = 0; k < p.dk; ++k) mem += Sh[k * p.dv + j] * kn[k];
            mem *= decay;
            const float v = row[2 * kd + h * p.dv + j];
            const float delta = (v - mem) * beta;
            float o = 0.0f;
            for (uint k = 0; k < p.dk; ++k) {
                float s = Sh[k * p.dv + j] * decay + kn[k] * delta;
                Sh[k * p.dv + j] = s;
                o += s * qn[k];
            }
            out[(ulong)t * p.n_v_heads * p.dv + h * p.dv + j] = o;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

struct AttnPrepParams {
    uint T;
    uint pos0;
    uint n_heads;       // 24
    uint n_kv;          // 4
    uint head_dim;      // 256
    uint rot;           // 64
    uint max_ctx;
    float eps;
    uint rope_off;      // rotary position = KV slot + rope_off (0 for the main model, 1 for the MTP head)
};

// Per token and head: q (from the interleaved [q | gate] q_proj output) and k get zero-centered RMSNorm +
// partial RoPE (rotate_half on the first `rot` dims); k and v are appended to the layer's KV cache.
// Grid: (n_heads + 2 * n_kv, T), head_dim threads.
kernel void ecq_attn_prep(device const float* qg     [[buffer(0)]],
                          device const float* kx     [[buffer(1)]],
                          device const float* vx     [[buffer(2)]],
                          device const ushort* qnw   [[buffer(3)]],
                          device const ushort* knw   [[buffer(4)]],
                          device const float* inv_freq [[buffer(5)]],
                          device float* qo           [[buffer(6)]],
                          device float* kc           [[buffer(7)]],
                          device float* vc           [[buffer(8)]],
                          constant AttnPrepParams& p [[buffer(9)]],
                          uint2 tgp                  [[threadgroup_position_in_grid]],
                          uint d                     [[thread_index_in_threadgroup]],
                          uint2 ntg                  [[threads_per_threadgroup]])
{
    const uint nthr = ntg.x;
    threadgroup float buf[512];
    threadgroup float red[32];
    const uint r = tgp.x, t = tgp.y, D = p.head_dim;
    const uint pos = p.pos0 + t;
    if (r >= p.n_heads + p.n_kv) {
        const uint kvh = r - p.n_heads - p.n_kv;
        vc[((ulong)pos * p.n_kv + kvh) * D + d] = vx[((ulong)t * p.n_kv + kvh) * D + d];
        return;
    }
    const bool is_q = r < p.n_heads;
    const uint hh = is_q ? r : r - p.n_heads;
    float x = is_q ? qg[(ulong)t * p.n_heads * 2 * D + hh * 2 * D + d] : kx[((ulong)t * p.n_kv + hh) * D + d];
    float ss = tg_sum(x * x, red, d, nthr);
    const float inv = precise::rsqrt(ss / float(D) + p.eps);
    const float wv = bf16f(is_q ? qnw[d] : knw[d]);
    x = x * inv * (1.0f + wv);
    buf[d] = x;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (d < p.rot) {
        const uint half_rot = p.rot / 2;
        const uint fi = d % half_rot;
        const float ang = float(pos + p.rope_off) * inv_freq[fi];
        const float c = precise::cos(ang), s = precise::sin(ang);
        const float other = d < half_rot ? -buf[d + half_rot] : buf[d - half_rot];
        x = x * c + other * s;
    }
    if (is_q) qo[((ulong)t * p.n_heads + hh) * D + d] = x;
    else kc[((ulong)pos * p.n_kv + hh) * D + d] = x;
}

// Causal GQA attention with the sigmoid output gate, one threadgroup per (head, token), head_dim threads.
// scores scratch: [n_heads][T][max_ctx]. Output o[t][h*D + d] = sigmoid(gate) * softmax(qK^T / sqrt(D)) V.
kernel void ecq_attention(device const float* q      [[buffer(0)]],
                          device const float* kc     [[buffer(1)]],
                          device const float* vc     [[buffer(2)]],
                          device const float* qg     [[buffer(3)]],
                          device float* scores       [[buffer(4)]],
                          device float* o            [[buffer(5)]],
                          constant AttnPrepParams& p [[buffer(6)]],
                          uint2 tgp                  [[threadgroup_position_in_grid]],
                          uint tid                   [[thread_index_in_threadgroup]],
                          uint2 ntg                  [[threads_per_threadgroup]])
{
    const uint nthr = ntg.x;
    threadgroup float red[32];
    const uint h = tgp.x, t = tgp.y, D = p.head_dim;
    const uint kvh = h / (p.n_heads / p.n_kv);
    const uint P = p.pos0 + t + 1;
    device const float* qh = q + ((ulong)t * p.n_heads + h) * D;
    device float* sc = scores + ((ulong)h * p.T + t) * p.max_ctx;
    const uint sg = tid / 32, lane = tid % 32, nsg = nthr / 32;
    const float scale = precise::rsqrt(float(D));
    for (uint pp = sg; pp < P; pp += nsg) {
        device const float* kr = kc + ((ulong)pp * p.n_kv + kvh) * D;
        float acc = 0.0f;
        for (uint i = lane; i < D; i += 32) acc += qh[i] * kr[i];
        acc = simd_sum(acc);
        if (lane == 0) sc[pp] = acc * scale;
    }
    threadgroup_barrier(mem_flags::mem_device);
    float m = -INFINITY;
    for (uint pp = tid; pp < P; pp += nthr) m = max(m, sc[pp]);
    m = tg_max(m, red, tid, nthr);
    float l = 0.0f;
    for (uint pp = tid; pp < P; pp += nthr) {
        float e = precise::exp(sc[pp] - m);
        sc[pp] = e;
        l += e;
    }
    l = tg_sum(l, red, tid, nthr);
    threadgroup_barrier(mem_flags::mem_device);
    const float il = 1.0f / l;
    for (uint d = tid; d < D; d += nthr) {
        float acc = 0.0f;
        for (uint pp = 0; pp < P; ++pp) acc += sc[pp] * vc[((ulong)pp * p.n_kv + kvh) * D + d];
        const float g = qg[(ulong)t * p.n_heads * 2 * D + h * 2 * D + D + d];
        o[(ulong)t * p.n_heads * D + h * D + d] = acc * il * sigmoid_f(g);
    }
}

// g = silu(g) * u, elementwise over n values.
kernel void ecq_swiglu(device float* g               [[buffer(0)]],
                       device const float* u         [[buffer(1)]],
                       constant uint& n              [[buffer(2)]],
                       uint i                        [[thread_position_in_grid]])
{
    if (i < n) g[i] = silu_f(g[i]) * u[i];
}

// ------------------------------------------------------------------------------------------------
// Decode matvec, R rows per simdgroup (x chunk loaded once, R weight streams in flight per lane).
// Grid: (ceil(out / (QMV_SIMDS * R)), 1), 32 * QMV_SIMDS threads.
// ------------------------------------------------------------------------------------------------

template <uint R>
kernel void ecq_qmv4r(device const uint4* qw        [[buffer(0)]],
                      device const half* scales     [[buffer(1)]],
                      device const half* zeros      [[buffer(2)]],
                      device const float* xr        [[buffer(3)]],
                      device const float* xsum      [[buffer(4)]],
                      device float* y               [[buffer(5)]],
                      constant QmvParams& p         [[buffer(6)]],
                      uint2 tgp                     [[threadgroup_position_in_grid]],
                      uint sg                       [[simdgroup_index_in_threadgroup]],
                      uint lane                     [[thread_index_in_simdgroup]])
{
    const uint row0 = (tgp.x * QMV_SIMDS + sg) * R;
    if (row0 >= p.out_dim) return;
    const uint chunks = p.in_dim / 32;
    const uint wpr4 = p.words_per_row / 4;
    float acc[R];
    for (uint r = 0; r < R; ++r) acc[r] = 0.0f;
    for (uint c = lane; c < chunks; c += 32) {
        device const float4* xv = (device const float4*)(xr + c * 32);
        float4 x0 = xv[0], x1 = xv[1], x2 = xv[2], x3 = xv[3], x4 = xv[4], x5 = xv[5], x6 = xv[6], x7 = xv[7];
        for (uint r = 0; r < R; ++r) {
            const uint row = min(row0 + r, p.out_dim - 1);
            uint4 w = qw[(ulong)row * wpr4 + c];
            float d = 0.0f;
            d += dot(float4(w.x & 0xFu, (w.x >> 4) & 0xFu, (w.x >> 8) & 0xFu, (w.x >> 12) & 0xFu), x0);
            d += dot(float4((w.x >> 16) & 0xFu, (w.x >> 20) & 0xFu, (w.x >> 24) & 0xFu, w.x >> 28), x1);
            d += dot(float4(w.y & 0xFu, (w.y >> 4) & 0xFu, (w.y >> 8) & 0xFu, (w.y >> 12) & 0xFu), x2);
            d += dot(float4((w.y >> 16) & 0xFu, (w.y >> 20) & 0xFu, (w.y >> 24) & 0xFu, w.y >> 28), x3);
            d += dot(float4(w.z & 0xFu, (w.z >> 4) & 0xFu, (w.z >> 8) & 0xFu, (w.z >> 12) & 0xFu), x4);
            d += dot(float4((w.z >> 16) & 0xFu, (w.z >> 20) & 0xFu, (w.z >> 24) & 0xFu, w.z >> 28), x5);
            d += dot(float4(w.w & 0xFu, (w.w >> 4) & 0xFu, (w.w >> 8) & 0xFu, (w.w >> 12) & 0xFu), x6);
            d += dot(float4((w.w >> 16) & 0xFu, (w.w >> 20) & 0xFu, (w.w >> 24) & 0xFu, w.w >> 28), x7);
            acc[r] += float(scales[(ulong)row * p.groups_per_row + (c >> 2)]) * d;
        }
    }
    for (uint r = 0; r < R; ++r) {
        const uint row = row0 + r;
        if (row >= p.out_dim) break;
        float a = acc[r];
        for (uint g = lane; g < p.groups_per_row; g += 32) a += float(zeros[(ulong)row * p.groups_per_row + g]) * xsum[g];
        a = simd_sum(a);
        if (lane == 0) y[row] = p.accumulate ? y[row] + a : a;
    }
}

template <uint R>
kernel void ecq_qmv3r(device const uint* qw         [[buffer(0)]],
                      device const half* scales     [[buffer(1)]],
                      device const half* zeros      [[buffer(2)]],
                      device const float* xr        [[buffer(3)]],
                      device const float* xsum      [[buffer(4)]],
                      device float* y               [[buffer(5)]],
                      constant QmvParams& p         [[buffer(6)]],
                      uint2 tgp                     [[threadgroup_position_in_grid]],
                      uint sg                       [[simdgroup_index_in_threadgroup]],
                      uint lane                     [[thread_index_in_simdgroup]])
{
    const uint row0 = (tgp.x * QMV_SIMDS + sg) * R;
    if (row0 >= p.out_dim) return;
    const uint chunks = p.in_dim / 32;
    float acc[R];
    for (uint r = 0; r < R; ++r) acc[r] = 0.0f;
    for (uint c = lane; c < chunks; c += 32) {
        float xv[32];
        device const float4* x4 = (device const float4*)(xr + c * 32);
        for (uint k = 0; k < 8; ++k) {
            float4 t = x4[k];
            xv[4 * k] = t.x; xv[4 * k + 1] = t.y; xv[4 * k + 2] = t.z; xv[4 * k + 3] = t.w;
        }
        for (uint r = 0; r < R; ++r) {
            const uint row = min(row0 + r, p.out_dim - 1);
            device const uint* wr = qw + (ulong)row * p.words_per_row + 3 * c;
            const uint w0 = wr[0], w1 = wr[1], w2 = wr[2];
            float d = 0.0f;
            for (uint j = 0; j < 10; ++j) d += float((w0 >> (3 * j)) & 7u) * xv[j];
            d += float((w0 >> 30) | ((w1 & 1u) << 2)) * xv[10];
            for (uint j = 11; j < 21; ++j) d += float((w1 >> (3 * j - 32)) & 7u) * xv[j];
            d += float((w1 >> 31) | ((w2 & 3u) << 1)) * xv[21];
            for (uint j = 22; j < 32; ++j) d += float((w2 >> (3 * j - 64)) & 7u) * xv[j];
            acc[r] += float(scales[(ulong)row * p.groups_per_row + (c >> 2)]) * d;
        }
    }
    for (uint r = 0; r < R; ++r) {
        const uint row = row0 + r;
        if (row >= p.out_dim) break;
        float a = acc[r];
        for (uint g = lane; g < p.groups_per_row; g += 32) a += float(zeros[(ulong)row * p.groups_per_row + g]) * xsum[g];
        a = simd_sum(a);
        if (lane == 0) y[row] = p.accumulate ? y[row] + a : a;
    }
}

#define ECQ_QMVR(R)                                                                                              \
    template [[host_name("ecq_qmv4r" #R)]] kernel void ecq_qmv4r<R>(device const uint4*, device const half*,    \
        device const half*, device const float*, device const float*, device float*, constant QmvParams&, uint2, \
        uint, uint);                                                                                             \
    template [[host_name("ecq_qmv3r" #R)]] kernel void ecq_qmv3r<R>(device const uint*, device const half*,     \
        device const half*, device const float*, device const float*, device float*, constant QmvParams&, uint2, \
        uint, uint);
ECQ_QMVR(2)
ECQ_QMVR(4)

// ------------------------------------------------------------------------------------------------
// Prefill GEMM: Y[t][r] (+)= sum_k X[t][k] * deq(W)[r][k] for a 32-row x 32-token tile per threadgroup.
// Weights are dequantized once per k-step (32 columns) into threadgroup memory; four simdgroups each
// accumulate a 16 x 16 block with simdgroup_matrix 8x8 multiply-accumulate.
// Grid: (out / 32, ceil(T / 32)), 128 threads.
// ------------------------------------------------------------------------------------------------

constant constexpr uint GM = 32;    // rows per tile
constant constexpr uint GN = 32;    // tokens per tile
constant constexpr uint GK = 32;    // k per step (one packed chunk)
constant constexpr uint GPAD = 36;  // padded row length in threadgroup memory

template <uint BITS>
kernel void ecq_qgemm(device const uint* qw         [[buffer(0)]],
                      device const half* scales     [[buffer(1)]],
                      device const half* zeros      [[buffer(2)]],
                      device const float* xr        [[buffer(3)]],
                      device const float* xsum_unused [[buffer(4)]],
                      device float* y               [[buffer(5)]],
                      constant QmmParams& p         [[buffer(6)]],
                      uint2 tgp                     [[threadgroup_position_in_grid]],
                      uint tid                      [[thread_index_in_threadgroup]],
                      uint sg                       [[simdgroup_index_in_threadgroup]])
{
    threadgroup float Ws[GM * GPAD];
    threadgroup float Xs[GN * GPAD];
    const uint r0 = tgp.x * GM;
    const uint t0 = tgp.y * GN;
    const uint sr = (sg & 1) * 16;   // simdgroup row offset within the tile
    const uint st = (sg >> 1) * 16;  // simdgroup token offset within the tile
    simdgroup_float8x8 acc[2][2];
    for (uint i = 0; i < 2; ++i)
        for (uint j = 0; j < 2; ++j) acc[i][j] = simdgroup_float8x8(0.0f);

    const uint chunks = p.in_dim / GK;
    for (uint c = 0; c < chunks; ++c) {
        // Dequantize W[r0 .. r0+32][32c .. 32c+32]: threads 0..31 one row each; threads 32..127 load X.
        if (tid < GM) {
            const uint row = r0 + tid;
            const float sc = float(scales[(ulong)row * p.groups_per_row + (c >> 2)]);
            const float zp = float(zeros[(ulong)row * p.groups_per_row + (c >> 2)]);
            threadgroup float* wd = Ws + tid * GPAD;
            if (BITS == 4) {
                device const uint* wr = qw + (ulong)row * p.words_per_row + 4 * c;
                for (uint k = 0; k < 4; ++k) {
                    const uint w = wr[k];
                    for (uint j = 0; j < 8; ++j) wd[8 * k + j] = float((w >> (4 * j)) & 0xFu) * sc + zp;
                }
            } else {
                device const uint* wr = qw + (ulong)row * p.words_per_row + 3 * c;
                const uint w0 = wr[0], w1 = wr[1], w2 = wr[2];
                for (uint j = 0; j < 10; ++j) wd[j] = float((w0 >> (3 * j)) & 7u) * sc + zp;
                wd[10] = float((w0 >> 30) | ((w1 & 1u) << 2)) * sc + zp;
                for (uint j = 11; j < 21; ++j) wd[j] = float((w1 >> (3 * j - 32)) & 7u) * sc + zp;
                wd[21] = float((w1 >> 31) | ((w2 & 3u) << 1)) * sc + zp;
                for (uint j = 22; j < 32; ++j) wd[j] = float((w2 >> (3 * j - 64)) & 7u) * sc + zp;
            }
        } else {
            for (uint e = tid - GM; e < GN * (GK / 4); e += 128 - GM) {
                const uint t = e / (GK / 4), q4 = e % (GK / 4);
                float4 v = float4(0.0f);
                if (t0 + t < p.n_tokens) v = *((device const float4*)(xr + (ulong)(t0 + t) * p.in_dim + c * GK) + q4);
                threadgroup float* xd = Xs + t * GPAD + 4 * q4;
                xd[0] = v.x; xd[1] = v.y; xd[2] = v.z; xd[3] = v.w;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint kk = 0; kk < GK; kk += 8) {
            simdgroup_float8x8 a[2], b[2];
            for (uint j = 0; j < 2; ++j) simdgroup_load(a[j], Xs + (st + 8 * j) * GPAD + kk, GPAD);
            for (uint i = 0; i < 2; ++i) simdgroup_load(b[i], Ws + (sr + 8 * i) * GPAD + kk, GPAD, ulong2(0, 0), true);
            for (uint j = 0; j < 2; ++j)
                for (uint i = 0; i < 2; ++i) simdgroup_multiply_accumulate(acc[i][j], a[j], b[i], acc[i][j]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    // Stage the 32 x 32 result (token-major) in Xs, then write the valid tokens.
    for (uint j = 0; j < 2; ++j)
        for (uint i = 0; i < 2; ++i) simdgroup_store(acc[i][j], Xs + (st + 8 * j) * GPAD + sr + 8 * i, GPAD);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint e = tid; e < GN * GM; e += 128) {
        const uint t = e / GM, r = e % GM;
        if (t0 + t >= p.n_tokens) continue;
        const ulong o = (ulong)(t0 + t) * p.out_dim + r0 + r;
        const float v = Xs[t * GPAD + r];
        y[o] = p.accumulate ? y[o] + v : v;
    }
}

template [[host_name("ecq_qgemm4")]] kernel void ecq_qgemm<4>(device const uint*, device const half*, device const half*,
    device const float*, device const float*, device float*, constant QmmParams&, uint2, uint, uint);
template [[host_name("ecq_qgemm3")]] kernel void ecq_qgemm<3>(device const uint*, device const half*, device const half*,
    device const float*, device const float*, device float*, constant QmmParams&, uint2, uint, uint);

// ------------------------------------------------------------------------------------------------
// Opt-in fast prefill GEMM (--fast-prefill). 64-row x FN-token tile (FN = 32, 48 or 64, picked by the host
// as the smallest that covers the chunk), k-step 64. All 128 threads dequantize weights to half in
// threadgroup memory; activations are staged as half; products accumulate in simdgroup_float8x8.
// Four simdgroups split the tile 2 (rows, 32 each) x 2 (tokens, FN/2 each); 8-token blocks past
// n_tokens are skipped. Not bit-identical to the reference; the exact path (ecq_qgemm) stays the default.
// Requirements (checked on the host): out % 64 == 0, in % 64 == 0, group size 128.
// Grid: (out / 64, ceil(T / FN)), 128 threads.
// ------------------------------------------------------------------------------------------------

constant constexpr uint FM = 64;    // rows per tile
constant constexpr uint FK = 64;    // k per step
constant constexpr uint FP = 72;    // padded row length (halfs) in threadgroup memory
constant constexpr uint FO = 68;    // padded output row length (floats)

template <uint BITS, uint FN>
kernel void ecq_qgemm_fast(device const uint* qw         [[buffer(0)]],
                           device const half* scales     [[buffer(1)]],
                           device const half* zeros      [[buffer(2)]],
                           device const float* xr        [[buffer(3)]],
                           device const float* xsum_unused [[buffer(4)]],
                           device float* y               [[buffer(5)]],
                           constant QmmParams& p         [[buffer(6)]],
                           constant uint& nsplit         [[buffer(7)]],
                           uint3 tgp                     [[threadgroup_position_in_grid]],
                           uint tid                      [[thread_index_in_threadgroup]],
                           uint sg                       [[simdgroup_index_in_threadgroup]])
{
    constexpr uint NJ = FN / 16;  // 8-token blocks per simdgroup
    constexpr uint KLOOP = (FM + FN) * FP / 2;  // floats used by Ws + Xs
    constexpr uint OUT = FN * FO;                // floats used by Os
    // Ws (half, FM x FP) and Xs (half, FN x FP) during the k loop; Os (float, FN x FO) afterwards.
    threadgroup float smem[KLOOP > OUT ? KLOOP : OUT];
    threadgroup half* Ws = (threadgroup half*)smem;
    threadgroup half* Xs = Ws + FM * FP;
    threadgroup float* Os = smem;

    const uint r0 = tgp.x * FM;
    const uint t0 = tgp.y * FN;
    const uint sr = (sg & 1) * 32;         // simdgroup rows [sr, sr + 32)
    const uint st = (sg >> 1) * (FN / 2);  // simdgroup tokens [st, st + FN / 2)
    const uint tv = p.n_tokens - t0;       // valid tokens in this tile (may exceed FN)
    const uint nj = st >= tv ? 0 : min(NJ, (tv - st + 7) / 8);
    simdgroup_float8x8 acc[4][NJ];
    for (uint i = 0; i < 4; ++i)
        for (uint j = 0; j < NJ; ++j) acc[i][j] = simdgroup_float8x8(0.0f);

    // Dequant assignment: thread -> (row, 32-column half of the k-step).
    const uint drow = tid >> 1, dh = tid & 1;
    const ulong row = r0 + drow;
    threadgroup half* wd = Ws + drow * FP + dh * 32;

    // Split-K: threadgroup z covers k-steps [c_begin, c_end) and, when nsplit > 1, writes its partial sums
    // to slice z of a [nsplit][T][out] scratch (ecq_splitk_reduce adds the slices in fixed order).
    const uint steps = p.in_dim / FK;
    const uint c_begin = tgp.z * steps / nsplit, c_end = (tgp.z + 1) * steps / nsplit;
    for (uint c = c_begin; c < c_end; ++c) {
        const uint chunk = 2 * c + dh;  // 32-value packed chunk index along the row
        const float sc = float(scales[row * p.groups_per_row + (c >> 1)]);
        const float zp = float(zeros[row * p.groups_per_row + (c >> 1)]);
        threadgroup half4* wd4 = (threadgroup half4*)wd;
        if (BITS == 4) {
            const uint4 w = *((device const uint4*)(qw + row * p.words_per_row) + chunk);
            const uint ws[4] = {w.x, w.y, w.z, w.w};
            for (uint k = 0; k < 4; ++k) {
                const uint u = ws[k];
                wd4[2 * k] = half4(float4(u & 0xFu, (u >> 4) & 0xFu, (u >> 8) & 0xFu, (u >> 12) & 0xFu) * sc + zp);
                wd4[2 * k + 1] = half4(float4((u >> 16) & 0xFu, (u >> 20) & 0xFu, (u >> 24) & 0xFu, u >> 28) * sc + zp);
            }
        } else {
            device const uint* wr = qw + row * p.words_per_row + 3 * chunk;
            const ulong lo = ulong(wr[0]) | (ulong(wr[1]) << 32);  // values 0..21 (value 21 straddles into w2)
            const uint w2 = wr[2];
            float v[32];
            for (uint j = 0; j < 21; ++j) v[j] = float((lo >> (3 * j)) & 7ul);
            v[21] = float((wr[1] >> 31) | ((w2 & 3u) << 1));
            for (uint j = 22; j < 32; ++j) v[j] = float((w2 >> (3 * j - 64)) & 7u);
            for (uint k = 0; k < 8; ++k) wd4[k] = half4(float4(v[4 * k], v[4 * k + 1], v[4 * k + 2], v[4 * k + 3]) * sc + zp);
        }
        for (uint e = tid; e < FN * (FK / 4); e += 128) {
            const uint t = e / (FK / 4), q4 = e % (FK / 4);
            float4 v = float4(0.0f);
            if (t < tv) v = *((device const float4*)(xr + (ulong)(t0 + t) * p.in_dim + c * FK) + q4);
            *((threadgroup half4*)(Xs + t * FP + 4 * q4)) = half4(v);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (nj > 0) {
            for (uint kk = 0; kk < FK; kk += 8) {
                simdgroup_half8x8 b[4];
                for (uint i = 0; i < 4; ++i) simdgroup_load(b[i], Ws + (sr + 8 * i) * FP + kk, FP);
                for (uint j = 0; j < NJ; ++j) {
                    if (j < nj) {
                        simdgroup_half8x8 a;
                        simdgroup_load(a, Xs + (st + 8 * j) * FP + kk, FP, ulong2(0, 0), true);
                        for (uint i = 0; i < 4; ++i) simdgroup_multiply_accumulate(acc[i][j], b[i], a, acc[i][j]);
                    }
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    // Stage the FN x 64 result (token-major) in Os, then write the valid tokens.
    for (uint j = 0; j < NJ; ++j)
        for (uint i = 0; i < 4; ++i) simdgroup_store(acc[i][j], Os + (st + 8 * j) * FO + sr + 8 * i, FO, ulong2(0, 0), true);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint e = tid; e < FN * FM; e += 128) {
        const uint t = e / FM, r = e % FM;
        if (t >= tv) continue;
        const ulong o = (ulong)(t0 + t) * p.out_dim + r0 + r;
        const float v = Os[t * FO + r];
        if (nsplit > 1) y[(ulong)tgp.z * p.n_tokens * p.out_dim + o] = v;
        else y[o] = p.accumulate ? y[o] + v : v;
    }
}

#define ECQ_QGEMM_FAST(BITS, FN)                                                                                  \
    template [[host_name("ecq_qgemm" #BITS "_f" #FN)]] kernel void ecq_qgemm_fast<BITS, FN>(device const uint*, \
        device const half*, device const half*, device const float*, device const float*, device float*,          \
        constant QmmParams&, constant uint&, uint3, uint, uint);
ECQ_QGEMM_FAST(4, 32)
ECQ_QGEMM_FAST(4, 48)
ECQ_QGEMM_FAST(4, 64)
ECQ_QGEMM_FAST(3, 32)
ECQ_QGEMM_FAST(3, 48)
ECQ_QGEMM_FAST(3, 64)

// y[i] (+)= sum_{s < nsplit} part[s * n + i], summed in s order (deterministic). One thread per element.
struct SplitKParams {
    uint n;
    uint nsplit;
    uint accumulate;
};

kernel void ecq_splitk_reduce(device const float* part  [[buffer(0)]],
                              device float* y           [[buffer(1)]],
                              constant SplitKParams& p  [[buffer(2)]],
                              uint i                    [[thread_position_in_grid]])
{
    if (i >= p.n) return;
    float v = 0.0f;
    for (uint s = 0; s < p.nsplit; ++s) v += part[(ulong)s * p.n + i];
    y[i] = p.accumulate ? y[i] + v : v;
}

// Opt-in fast prefill variant of ecq_deltanet (same math, different summation order): the state stays in
// registers for the whole chunk. Grid: (n_v_heads, dv / 32) threadgroups of 128 threads; lane = value
// column (32 per threadgroup), simdgroup = quarter of the key dimension (32 rows each).
// Requirements (checked on the host): dk == 128, dv % 32 == 0.
kernel void ecq_deltanet_fast(device const float* conv    [[buffer(0)]],
                              device const float* ab      [[buffer(1)]],
                              device const ushort* A_log  [[buffer(2)]],
                              device const ushort* dt_b   [[buffer(3)]],
                              device float* S             [[buffer(4)]],
                              device float* out           [[buffer(5)]],
                              constant DeltaParams& p     [[buffer(6)]],
                              uint2 tgp                   [[threadgroup_position_in_grid]],
                              uint tid                    [[thread_index_in_threadgroup]],
                              uint sg                     [[simdgroup_index_in_threadgroup]],
                              uint lane                   [[thread_index_in_simdgroup]])
{
    threadgroup float qn[128];
    threadgroup float kn[128];
    threadgroup float part[4][32];
    threadgroup float red[2][4];
    const uint h = tgp.x;
    const uint j = tgp.y * 32 + lane;  // value column
    const uint k0 = sg * 32;           // key rows owned by this simdgroup
    const uint kh = h / (p.n_v_heads / p.n_k_heads);
    const uint kd = p.n_k_heads * p.dk;
    device float* Sh = S + (ulong)h * p.dk * p.dv;
    float s[32];
    for (uint k = 0; k < 32; ++k) s[k] = Sh[(k0 + k) * p.dv + j];
    const float A = -precise::exp(bf16f(A_log[h]));
    const float dtb = bf16f(dt_b[h]);
    const float qscale = precise::rsqrt(float(p.dk));
    for (uint t = 0; t < p.T; ++t) {
        device const float* row = conv + (ulong)t * p.conv_dim;
        const float qv = row[kh * p.dk + tid], kv = row[kd + kh * p.dk + tid];
        const float qs = simd_sum(qv * qv), ks = simd_sum(kv * kv);
        if (lane == 0) { red[0][sg] = qs; red[1][sg] = ks; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float qi = precise::rsqrt(red[0][0] + red[0][1] + red[0][2] + red[0][3] + 1e-6f) * qscale;
        const float ki = precise::rsqrt(red[1][0] + red[1][1] + red[1][2] + red[1][3] + 1e-6f);
        qn[tid] = qv * qi;
        kn[tid] = kv * ki;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const float a = ab[(ulong)t * p.ab_stride + h] + dtb;
        const float sp = a > 20.0f ? a : precise::log(1.0f + precise::exp(a));
        const float decay = precise::exp(A * sp);
        const float beta = sigmoid_f(ab[(ulong)t * p.ab_stride + p.n_v_heads + h]);
        float m = 0.0f;
        for (uint k = 0; k < 32; ++k) m += s[k] * kn[k0 + k];
        part[sg][lane] = m;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float mem = (part[0][lane] + part[1][lane] + part[2][lane] + part[3][lane]) * decay;
        const float delta = (row[2 * kd + h * p.dv + j] - mem) * beta;
        float o = 0.0f;
        for (uint k = 0; k < 32; ++k) {
            s[k] = s[k] * decay + kn[k0 + k] * delta;
            o += s[k] * qn[k0 + k];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        part[sg][lane] = o;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0) out[(ulong)t * p.n_v_heads * p.dv + h * p.dv + j] = part[0][lane] + part[1][lane] + part[2][lane] + part[3][lane];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    for (uint k = 0; k < 32; ++k) Sh[(k0 + k) * p.dv + j] = s[k];
}

// ------------------------------------------------------------------------------------------------
// Speculative-decoding verify matvec: the decode kernels ecq_qmv4r / ecq_qmv3r applied to T token rows at once.
// Each weight chunk is read once and used for all T rows. For every row the arithmetic is the same sequence of
// float operations as the single-token kernel with the same R, so row t of the result is bit-identical to a
// one-token decode step on that row (this is what makes speculative output token-identical to plain greedy).
// x rows: xr + t * in_dim, xsum rows: xsum + t * groups_per_row, y rows: y + t * out_dim.
// Grid: (ceil(out / (QMV_SIMDS * R)), 1), 32 * QMV_SIMDS threads.
// ------------------------------------------------------------------------------------------------

// Four 4-bit fields of w starting at bit s, as exact floats: (2^23 + n) has the bit pattern 0x4B000000 | n, so
// subtracting 2^23 gives float(n) exactly (same values as float(uint) conversion, fewer instructions).
static inline float4 nib4(uint w, uint s) {
    const uint4 v = (uint4(w) >> uint4(s, s + 4, s + 8, s + 12)) & 0xFu;
    return as_type<float4>(v | 0x4B000000u) - 8388608.0f;
}

template <uint R, uint T>
kernel void ecq_qmv4rt(device const uint4* qw        [[buffer(0)]],
                       device const half* scales     [[buffer(1)]],
                       device const half* zeros      [[buffer(2)]],
                       device const float* xr        [[buffer(3)]],
                       device const float* xsum      [[buffer(4)]],
                       device float* y               [[buffer(5)]],
                       constant QmvParams& p         [[buffer(6)]],
                       uint2 tgp                     [[threadgroup_position_in_grid]],
                       uint sg                       [[simdgroup_index_in_threadgroup]],
                       uint lane                     [[thread_index_in_simdgroup]])
{
    const uint row0 = (tgp.x * QMV_SIMDS + sg) * R;
    if (row0 >= p.out_dim) return;
    const uint chunks = p.in_dim / 32;
    const uint wpr4 = p.words_per_row / 4;
    float acc[T][R];
    for (uint t = 0; t < T; ++t)
        for (uint r = 0; r < R; ++r) acc[t][r] = 0.0f;
    for (uint c = lane; c < chunks; c += 32) {
        // all R weight words and scales are requested before any arithmetic (more loads in flight per lane)
        uint4 wr[R];
        float scr[R];
        #pragma unroll
        for (uint r = 0; r < R; ++r) {
            const uint row = min(row0 + r, p.out_dim - 1);
            wr[r] = qw[(ulong)row * wpr4 + c];
            scr[r] = float(scales[(ulong)row * p.groups_per_row + (c >> 2)]);
        }
        #pragma unroll
        for (uint r = 0; r < R; ++r) {
            const uint4 w = wr[r];
            const float sc = scr[r];
            // per token, the same sequence of eight float4 dot products as the one-token kernel; the input chunk is
            // loaded once for all rows (this kernel is bandwidth bound) and the nibbles are unpacked once per row
            // (same values as the one-token kernel's float(uint) conversions)
            const float4 w0 = nib4(w.x, 0), w1 = nib4(w.x, 16), w2 = nib4(w.y, 0), w3 = nib4(w.y, 16);
            const float4 w4 = nib4(w.z, 0), w5 = nib4(w.z, 16), w6 = nib4(w.w, 0), w7 = nib4(w.w, 16);
            #pragma unroll
            for (uint t = 0; t < T; ++t) {
                device const float4* xv = (device const float4*)(xr + (ulong)t * p.in_dim + c * 32);
                float d = 0.0f;
                d += dot(w0, xv[0]);
                d += dot(w1, xv[1]);
                d += dot(w2, xv[2]);
                d += dot(w3, xv[3]);
                d += dot(w4, xv[4]);
                d += dot(w5, xv[5]);
                d += dot(w6, xv[6]);
                d += dot(w7, xv[7]);
                acc[t][r] += sc * d;
            }
        }
    }
    for (uint r = 0; r < R; ++r) {
        const uint row = row0 + r;
        if (row >= p.out_dim) break;
        for (uint t = 0; t < T; ++t) {
            float a = acc[t][r];
            device const float* xst = xsum + (ulong)t * p.groups_per_row;
            for (uint g = lane; g < p.groups_per_row; g += 32) a += float(zeros[(ulong)row * p.groups_per_row + g]) * xst[g];
            a = simd_sum(a);
            const ulong o = (ulong)t * p.out_dim + row;
            if (lane == 0) y[o] = p.accumulate ? y[o] + a : a;
        }
    }
}

template <uint R, uint T>
kernel void ecq_qmv3rt(device const uint* qw         [[buffer(0)]],
                       device const half* scales     [[buffer(1)]],
                       device const half* zeros      [[buffer(2)]],
                       device const float* xr        [[buffer(3)]],
                       device const float* xsum      [[buffer(4)]],
                       device float* y               [[buffer(5)]],
                       constant QmvParams& p         [[buffer(6)]],
                       uint2 tgp                     [[threadgroup_position_in_grid]],
                       uint sg                       [[simdgroup_index_in_threadgroup]],
                       uint lane                     [[thread_index_in_simdgroup]])
{
    const uint row0 = (tgp.x * QMV_SIMDS + sg) * R;
    if (row0 >= p.out_dim) return;
    const uint chunks = p.in_dim / 32;
    float acc[T][R];
    for (uint t = 0; t < T; ++t)
        for (uint r = 0; r < R; ++r) acc[t][r] = 0.0f;
    for (uint c = lane; c < chunks; c += 32) {
        #pragma unroll
        for (uint r = 0; r < R; ++r) {
            const uint row = min(row0 + r, p.out_dim - 1);
            device const uint* wr = qw + (ulong)row * p.words_per_row + 3 * c;
            const uint w0 = wr[0], w1 = wr[1], w2 = wr[2];
            const float sc = float(scales[(ulong)row * p.groups_per_row + (c >> 2)]);
            // the 32 3-bit codes, unpacked once per row and chunk with vector shifts; (2^23 + n) - 2^23 = float(n)
            // exactly, so the values equal the one-token kernel's float((w >> s) & 7) conversions
            const uint4 u[8] = {
                (uint4(w0) >> uint4(0, 3, 6, 9)) & 7u,
                (uint4(w0) >> uint4(12, 15, 18, 21)) & 7u,
                uint4((w0 >> 24) & 7u, (w0 >> 27) & 7u, (w0 >> 30) | ((w1 & 1u) << 2), (w1 >> 1) & 7u),
                (uint4(w1) >> uint4(4, 7, 10, 13)) & 7u,
                (uint4(w1) >> uint4(16, 19, 22, 25)) & 7u,
                uint4((w1 >> 28) & 7u, (w1 >> 31) | ((w2 & 3u) << 1), (w2 >> 2) & 7u, (w2 >> 5) & 7u),
                (uint4(w2) >> uint4(8, 11, 14, 17)) & 7u,
                (uint4(w2) >> uint4(20, 23, 26, 29)) & 7u};
            // per token, the same sequential multiply-add order (code 0 to 31) as the one-token kernel; codes are
            // unpacked four at a time and inputs read from cache as needed, so few values are held in registers
            // (occupancy, not arithmetic, limits this kernel)
            float d[T];
            #pragma unroll
            for (uint t = 0; t < T; ++t) d[t] = 0.0f;
            #pragma unroll
            for (uint k = 0; k < 8; ++k) {
                const float4 wk = as_type<float4>(u[k] | 0x4B000000u) - 8388608.0f;
                #pragma unroll
                for (uint t = 0; t < T; ++t) {
                    const float4 xk = ((device const float4*)(xr + (ulong)t * p.in_dim + c * 32))[k];
                    d[t] += wk.x * xk.x;
                    d[t] += wk.y * xk.y;
                    d[t] += wk.z * xk.z;
                    d[t] += wk.w * xk.w;
                }
            }
            #pragma unroll
            for (uint t = 0; t < T; ++t) acc[t][r] += sc * d[t];
        }
    }
    for (uint r = 0; r < R; ++r) {
        const uint row = row0 + r;
        if (row >= p.out_dim) break;
        for (uint t = 0; t < T; ++t) {
            float a = acc[t][r];
            device const float* xst = xsum + (ulong)t * p.groups_per_row;
            for (uint g = lane; g < p.groups_per_row; g += 32) a += float(zeros[(ulong)row * p.groups_per_row + g]) * xst[g];
            a = simd_sum(a);
            const ulong o = (ulong)t * p.out_dim + row;
            if (lane == 0) y[o] = p.accumulate ? y[o] + a : a;
        }
    }
}

#define ECQ_QMVRT(R, T)                                                                                            \
    template [[host_name("ecq_qmv4r" #R "t" #T)]] kernel void ecq_qmv4rt<R, T>(device const uint4*,                \
        device const half*, device const half*, device const float*, device const float*, device float*,           \
        constant QmvParams&, uint2, uint, uint);                                                                   \
    template [[host_name("ecq_qmv3r" #R "t" #T)]] kernel void ecq_qmv3rt<R, T>(device const uint*,                 \
        device const half*, device const half*, device const float*, device const float*, device float*,           \
        constant QmvParams&, uint2, uint, uint);
ECQ_QMVRT(2, 1)
ECQ_QMVRT(2, 2)
ECQ_QMVRT(2, 3)
ECQ_QMVRT(2, 4)
ECQ_QMVRT(4, 1)
ECQ_QMVRT(4, 2)
ECQ_QMVRT(4, 3)
ECQ_QMVRT(4, 4)
ECQ_QMVRT(8, 1)
ECQ_QMVRT(8, 2)
ECQ_QMVRT(8, 3)
ECQ_QMVRT(8, 4)

// dst[i] = src[i] for n float4 values (state snapshots for speculative rollback). Grid: n threads.
kernel void ecq_copy4(device const float4* src [[buffer(0)]],
                      device float4* dst       [[buffer(1)]],
                      constant uint& n         [[buffer(2)]],
                      uint i                   [[thread_position_in_grid]])
{
    if (i < n) dst[i] = src[i];
}
