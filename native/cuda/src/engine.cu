// CUDA forward pass of a Qwen3.5 hybrid text model; see engine.h. Kernels follow the reference in
// python/reference_runner.py, which python/tests/test_reference_arch.py checks against Hugging Face transformers.
#include "engine.h"

#include <cuda_fp16.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>

#include "sha256.h"

namespace ecq::cuda {

namespace {

constexpr uint32_t kMaxConvK = 8;      // depthwise conv taps held in registers
constexpr uint32_t kMaxKeyChunks = 8;  // DeltaNet key head dim / 32, state column held in registers
constexpr uint32_t kDeltaWarps = 8;    // warps per block in the delta rule kernel

// ---------------------------------------------------------------- reductions (blockDim a multiple of 32)

__device__ __forceinline__ float neg_inf() { return -__int_as_float(0x7f800000); }

__device__ __forceinline__ float warp_sum(float v) {
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}

__device__ __forceinline__ float warp_max(float v) {
    for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
    return v;
}

// Every thread gets the block total. sh holds at least 32 floats; the leading barrier lets callers reuse it.
__device__ float block_sum(float v, float* sh) {
    const uint32_t lane = threadIdx.x & 31, w = threadIdx.x >> 5, nw = blockDim.x >> 5;
    v = warp_sum(v);
    __syncthreads();
    if (lane == 0) sh[w] = v;
    __syncthreads();
    return warp_sum(lane < nw ? sh[lane] : 0.f);
}

__device__ float block_max(float v, float* sh) {
    const uint32_t lane = threadIdx.x & 31, w = threadIdx.x >> 5, nw = blockDim.x >> 5;
    v = warp_max(v);
    __syncthreads();
    if (lane == 0) sh[w] = v;
    __syncthreads();
    return warp_max(lane < nw ? sh[lane] : neg_inf());
}

__device__ __forceinline__ float silu(float x) { return x / (1.f + expf(-x)); }
__device__ __forceinline__ float sigmoid(float x) { return 1.f / (1.f + expf(-x)); }

// ---------------------------------------------------------------- kernels

// out[t] = weight_q[id_t] * weight_scale[id_t]; grid (ceil(H / blockDim), T).
__global__ void k_embed(const int8_t* __restrict__ q, const __half* __restrict__ s, const int32_t* __restrict__ ids,
                        uint32_t H, float* __restrict__ out) {
    const uint32_t t = blockIdx.y;
    const size_t id = static_cast<size_t>(ids[t]);
    const float sc = __half2float(s[id]);
    for (uint32_t i = blockIdx.x * blockDim.x + threadIdx.x; i < H; i += gridDim.x * blockDim.x)
        out[static_cast<size_t>(t) * H + i] = static_cast<float>(q[id * H + i]) * sc;
}

// Zero-centred RMSNorm, y = x * rsqrt(mean(x^2) + eps) * (1 + w); one block per row.
__global__ void k_rmsnorm1p(const float* __restrict__ x, const float* __restrict__ w, uint32_t dim, float eps,
                            float* __restrict__ y) {
    __shared__ float sh[32];
    const float* xr = x + static_cast<size_t>(blockIdx.x) * dim;
    float* yr = y + static_cast<size_t>(blockIdx.x) * dim;
    float ss = 0.f;
    for (uint32_t i = threadIdx.x; i < dim; i += blockDim.x) ss += xr[i] * xr[i];
    ss = block_sum(ss, sh);
    const float inv = rsqrtf(ss / static_cast<float>(dim) + eps);
    for (uint32_t i = threadIdx.x; i < dim; i += blockDim.x) yr[i] = xr[i] * inv * (1.f + w[i]);
}

// DeltaNet gates, grid (value heads, tokens): beta = sigmoid(x . wb), g = -exp(A_log) * softplus(x . wa + dt_bias).
__global__ void k_lin_gates(const float* __restrict__ h, const float* __restrict__ wa, const float* __restrict__ wb,
                            const float* __restrict__ a_log, const float* __restrict__ dt_bias, uint32_t H,
                            uint32_t lv, float* __restrict__ g, float* __restrict__ beta) {
    const uint32_t hh = blockIdx.x, t = blockIdx.y;
    const float* x = h + static_cast<size_t>(t) * H;
    const float* ra = wa + static_cast<size_t>(hh) * H;
    const float* rb = wb + static_cast<size_t>(hh) * H;
    float a = 0.f, b = 0.f;
    for (uint32_t i = threadIdx.x; i < H; i += blockDim.x) {
        a += x[i] * ra[i];
        b += x[i] * rb[i];
    }
    __shared__ float sh[32];
    a = block_sum(a, sh);
    b = block_sum(b, sh);
    if (threadIdx.x == 0) {
        const float ap = a + dt_bias[hh];
        const float sp = ap > 20.f ? ap : log1pf(expf(ap));  // torch softplus, beta 1, threshold 20
        g[static_cast<size_t>(t) * lv + hh] = -expf(a_log[hh]) * sp;
        beta[static_cast<size_t>(t) * lv + hh] = sigmoid(b);
    }
}

// Causal depthwise conv over [state (K-1 rows, oldest first); in (T rows)] then SiLU; one thread per channel.
// The state ends as the last K-1 input rows, before the activation.
__global__ void k_conv_silu(const float* __restrict__ in, float* __restrict__ state, const float* __restrict__ w,
                            uint32_t C, uint32_t K, uint32_t T, float* __restrict__ out) {
    const uint32_t c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) return;
    float win[kMaxConvK], wk[kMaxConvK];
#pragma unroll
    for (uint32_t j = 0; j < kMaxConvK; ++j) {
        wk[j] = j < K ? w[static_cast<size_t>(c) * K + j] : 0.f;
        win[j] = j + 1 < K ? state[static_cast<size_t>(j) * C + c] : 0.f;
    }
    for (uint32_t t = 0; t < T; ++t) {
        win[K - 1] = in[static_cast<size_t>(t) * C + c];
        float acc = 0.f;
#pragma unroll
        for (uint32_t j = 0; j < kMaxConvK; ++j)
            if (j < K) acc += wk[j] * win[j];
        out[static_cast<size_t>(t) * C + c] = silu(acc);
#pragma unroll
        for (uint32_t j = 0; j + 1 < kMaxConvK; ++j)
            if (j + 1 < K) win[j] = win[j + 1];
    }
#pragma unroll
    for (uint32_t j = 0; j + 1 < kMaxConvK; ++j)
        if (j + 1 < K) state[static_cast<size_t>(j) * C + c] = win[j];
}

// In place L2 norm (x * rsqrt(sum x^2 + 1e-6)) of the q and k heads of the conv output; q is then scaled by
// dk^-0.5. grid (T, 2 * lk), blockDim dk; head hh starts at column hh * dk for q (hh < lk) and k alike.
__global__ void k_l2norm_qk(float* __restrict__ buf, uint32_t C, uint32_t lk, uint32_t dk, float qscale) {
    __shared__ float sh[32];
    const uint32_t t = blockIdx.x, hh = blockIdx.y, i = threadIdx.x;
    float* p = buf + static_cast<size_t>(t) * C + static_cast<size_t>(hh) * dk;
    float v = p[i];
    const float ss = block_sum(v * v, sh);
    v = v * rsqrtf(ss + 1e-6f);
    if (hh < lk) v *= qscale;
    p[i] = v;
}

// Gated delta rule, one warp per (value head h, value column j), state column S[h][j][:] in registers:
//   S *= exp(g); kv = S . k; delta = (v - kv) * beta; S += k * delta; o = S . q
// State layout [lv][dv][dk]. Value head h reads key head h / (lv / lk).
__global__ void k_delta_rule(const float* __restrict__ conv, const float* __restrict__ g,
                             const float* __restrict__ beta, float* __restrict__ S, uint32_t T, uint32_t C,
                             uint32_t lk, uint32_t lv, uint32_t dk, uint32_t dv, float* __restrict__ core) {
    const uint32_t lane = threadIdx.x & 31;
    const uint32_t gw = blockIdx.x * kDeltaWarps + (threadIdx.x >> 5);
    if (gw >= lv * dv) return;
    const uint32_t h = gw / dv, j = gw % dv, kh = h / (lv / lk), R = dk / 32;
    const uint32_t kd = lk * dk, vd = lv * dv;
    float* sp = S + static_cast<size_t>(gw) * dk;
    float s[kMaxKeyChunks];
#pragma unroll
    for (uint32_t r = 0; r < kMaxKeyChunks; ++r) s[r] = r < R ? sp[lane + 32 * r] : 0.f;
    for (uint32_t t = 0; t < T; ++t) {
        const float* row = conv + static_cast<size_t>(t) * C;
        const float* qv = row + kh * dk;
        const float* kv_ = row + kd + kh * dk;
        const float vval = row[2 * kd + h * dv + j];
        const float decay = expf(g[static_cast<size_t>(t) * lv + h]);
        const float bt = beta[static_cast<size_t>(t) * lv + h];
        float kr[kMaxKeyChunks];
        float kv = 0.f;
#pragma unroll
        for (uint32_t r = 0; r < kMaxKeyChunks; ++r) {
            if (r < R) {
                s[r] *= decay;
                kr[r] = kv_[lane + 32 * r];
                kv += s[r] * kr[r];
            }
        }
        kv = warp_sum(kv);
        const float delta = (vval - kv) * bt;
        float o = 0.f;
#pragma unroll
        for (uint32_t r = 0; r < kMaxKeyChunks; ++r) {
            if (r < R) {
                s[r] += kr[r] * delta;
                o += s[r] * qv[lane + 32 * r];
            }
        }
        o = warp_sum(o);
        if (lane == 0) core[static_cast<size_t>(t) * vd + static_cast<size_t>(h) * dv + j] = o;
    }
#pragma unroll
    for (uint32_t r = 0; r < kMaxKeyChunks; ++r)
        if (r < R) sp[lane + 32 * r] = s[r];
}

// In place gated RMSNorm per (token, value head): o = w * (o * rsqrt(mean(o^2) + eps)) * silu(z). Plain w, not 1 + w.
__global__ void k_gated_norm(float* __restrict__ core, const float* __restrict__ z, const float* __restrict__ w,
                             uint32_t dv, float eps) {
    __shared__ float sh[32];
    const size_t base = static_cast<size_t>(blockIdx.x) * dv;
    const uint32_t i = threadIdx.x;
    const float o = core[base + i];
    const float ss = block_sum(o * o, sh);
    const float inv = rsqrtf(ss / static_cast<float>(dv) + eps);
    core[base + i] = (w[i] * (o * inv)) * silu(z[base + i]);
}

// KV cache element access: f32, or fp16 rounded to nearest (accumulation always stays f32).
__device__ __forceinline__ void kv_store(float* p, float v) { *p = v; }
__device__ __forceinline__ void kv_store(__half* p, float v) { *p = __float2half_rn(v); }
// Eight consecutive cache values as f32; p is 16 byte aligned (head_dim % 8 == 0, rows start at multiples of 8).
__device__ __forceinline__ void kv_load8(const float* p, float* o) {
    const float4 a = reinterpret_cast<const float4*>(p)[0], b = reinterpret_cast<const float4*>(p)[1];
    o[0] = a.x, o[1] = a.y, o[2] = a.z, o[3] = a.w, o[4] = b.x, o[5] = b.y, o[6] = b.z, o[7] = b.w;
}
__device__ __forceinline__ void kv_load8(const __half* p, float* o) {
    const uint4 u = *reinterpret_cast<const uint4*>(p);
    const __half2* h = reinterpret_cast<const __half2*>(&u);
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        const float2 f = __half22float2(h[k]);
        o[2 * k] = f.x;
        o[2 * k + 1] = f.y;
    }
}

// Full attention prep. grid (T, nh + nkv), blockDim hd. Query heads: split q_proj's per head [query | gate],
// q_norm (1 + w), partial RoPE. Key heads: k_norm, RoPE, then K and V land in the cache at row pos + t.
// RoPE rotates the first rot dims with rotate_half: angle = float(pos) * inv_freq[i mod rot/2].
template <typename KV>
__global__ void k_attn_prep(const float* __restrict__ qfull, const float* __restrict__ kin,
                            const float* __restrict__ vin, const float* __restrict__ qnw, const float* __restrict__ knw,
                            const float* __restrict__ inv_freq, const int32_t* __restrict__ d_pos, uint32_t nh,
                            uint32_t nkv, uint32_t hd, uint32_t rot, float eps, float* __restrict__ q,
                            float* __restrict__ gate, void* __restrict__ kcache, void* __restrict__ vcache) {
    extern __shared__ float sm[];
    float* buf = sm;
    float* red = sm + hd;
    const uint32_t t = blockIdx.x, hh = blockIdx.y, i = threadIdx.x;
    const uint32_t pos = static_cast<uint32_t>(d_pos[0]) + t;
    const bool isq = hh < nh;
    const uint32_t kh = isq ? 0 : hh - nh;
    float v;
    if (isq) {
        const float* src = qfull + (static_cast<size_t>(t) * nh + hh) * 2 * hd;
        v = src[i];
        gate[(static_cast<size_t>(t) * nh + hh) * hd + i] = src[hd + i];
    } else {
        v = kin[(static_cast<size_t>(t) * nkv + kh) * hd + i];
    }
    const float ss = block_sum(v * v, red);
    const float inv = rsqrtf(ss / static_cast<float>(hd) + eps);
    v = v * inv * (1.f + (isq ? qnw : knw)[i]);
    buf[i] = v;
    __syncthreads();
    const uint32_t half = rot / 2;
    if (i < rot) {
        const uint32_t f = i < half ? i : i - half;
        const float ang = static_cast<float>(pos) * inv_freq[f];
        const float c = cosf(ang), s = sinf(ang);
        v = i < half ? buf[i] * c - buf[i + half] * s : buf[i] * c + buf[i - half] * s;
    }
    if (isq) {
        q[(static_cast<size_t>(t) * nh + hh) * hd + i] = v;
    } else {
        const size_t dst = (static_cast<size_t>(pos) * nkv + kh) * hd + i;
        kv_store(static_cast<KV*>(kcache) + dst, v);
        kv_store(static_cast<KV*>(vcache) + dst, vin[(static_cast<size_t>(t) * nkv + kh) * hd + i]);
    }
}

// Causal GQA attention in two kernels, so the context length is bounded by the cache and not by shared memory.
// k_attn_split: grid (T, nkv, S), blockDim kAttnWarps * 32. Block (t, kvh, s) takes keys [s * kps, (s + 1) * kps)
// that query t (at pos + t) may see, for all G query heads of key head kvh, so each K and V row is read once per
// block. Each warp runs an online softmax over every kAttnWarps-th key; lane l holds dims [8l, 8l + 8). The warps are
// merged in shared memory and the block writes, per head, the running max m, the sum l = sum exp(score - m), and the
// unnormalized sum of exp(score - m) * V. A split with no visible key writes l = 0 and nothing else.
constexpr uint32_t kAttnWarps = 8;
constexpr uint32_t kAttnKeysPerSplit = 256;   // decode: fixed, so the captured graph covers every position
constexpr uint32_t kAttnPrefillSplits = 8;    // prefill: at most this many splits per query

// Register budget. With __launch_bounds__(256), ptxas squeezes the small G = 1 instances to 40 registers and spills
// 4 to 16 bytes to local memory. __maxnreg__(255) (CUDA 12.4+) lets every instance take what it needs (G = 1: about
// 50, G = 8: about 230) without spilling; 255 registers x 256 threads still fits the 64K register file, so a block of
// kAttnWarps * 32 threads always launches. Older toolkits keep __launch_bounds__ and its harmless spill warning.
static_assert(kAttnWarps * 32 * 255 <= 65536, "k_attn_split block must fit the register file at 255 registers");
#if defined(__CUDACC_VER_MAJOR__) && (__CUDACC_VER_MAJOR__ > 12 || (__CUDACC_VER_MAJOR__ == 12 && __CUDACC_VER_MINOR__ >= 4))
#define ECQ_ATTN_SPLIT_BOUNDS __maxnreg__(255)
#else
#define ECQ_ATTN_SPLIT_BOUNDS __launch_bounds__(kAttnWarps * 32)
#endif

template <typename KV, int G>
__global__ void ECQ_ATTN_SPLIT_BOUNDS
k_attn_split(const float* __restrict__ q, const void* __restrict__ kcache, const void* __restrict__ vcache,
             const int32_t* __restrict__ d_pos, uint32_t nh, uint32_t nkv, uint32_t hd, float scale, uint32_t kps,
             float2* __restrict__ part_ml, float* __restrict__ part_acc) {
    extern __shared__ float sm[];
    float* qs = sm;                                                         // [G, hd]
    float* wacc = sm + G * hd;                                              // [warps, G, hd]
    float2* wml = reinterpret_cast<float2*>(wacc + kAttnWarps * G * hd);   // [warps, G]
    const KV* kc = static_cast<const KV*>(kcache);
    const KV* vc = static_cast<const KV*>(vcache);
    const uint32_t t = blockIdx.x, kvh = blockIdx.y, sp = blockIdx.z, S = gridDim.z;
    const uint32_t lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const uint32_t nk = static_cast<uint32_t>(d_pos[0]) + t + 1;
    const uint32_t j0 = sp * kps, j1 = min(j0 + kps, nk);
    const uint32_t h0 = kvh * G;
    if (j0 >= nk) {
        if (threadIdx.x < G) part_ml[(static_cast<size_t>(t) * nh + h0 + threadIdx.x) * S + sp] = make_float2(0.f, 0.f);
        return;
    }
    for (uint32_t i = threadIdx.x; i < G * hd; i += blockDim.x) qs[i] = q[(static_cast<size_t>(t) * nh + h0) * hd + i];
    __syncthreads();
    const bool act = lane < hd / 8;
    const uint32_t off = lane * 8;
    float qr[G][8], acc[G][8], m[G], l[G];
#pragma unroll
    for (int h = 0; h < G; ++h) {
        m[h] = neg_inf();
        l[h] = 0.f;
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            qr[h][e] = act ? qs[h * hd + off + e] : 0.f;
            acc[h][e] = 0.f;
        }
    }
    float kv[8];
    for (uint32_t j = j0 + warp; j < j1; j += kAttnWarps) {
        const size_t row = (static_cast<size_t>(j) * nkv + kvh) * hd + off;
        if (act) {
            kv_load8(kc + row, kv);
        } else {
#pragma unroll
            for (int e = 0; e < 8; ++e) kv[e] = 0.f;
        }
        float s[G];
#pragma unroll
        for (int h = 0; h < G; ++h) {
            float d = 0.f;
#pragma unroll
            for (int e = 0; e < 8; ++e) d += qr[h][e] * kv[e];
            s[h] = warp_sum(d) * scale;
        }
        if (act) kv_load8(vc + row, kv);
#pragma unroll
        for (int h = 0; h < G; ++h) {
            const float mn = fmaxf(m[h], s[h]);
            const float a = expf(m[h] - mn), p = expf(s[h] - mn);
            l[h] = l[h] * a + p;
#pragma unroll
            for (int e = 0; e < 8; ++e) acc[h][e] = acc[h][e] * a + p * kv[e];
            m[h] = mn;
        }
    }
#pragma unroll
    for (int h = 0; h < G; ++h) {
        if (act)
#pragma unroll
            for (int e = 0; e < 8; ++e) wacc[(warp * G + h) * hd + off + e] = acc[h][e];
        if (lane == 0) wml[warp * G + h] = make_float2(m[h], l[h]);
    }
    __syncthreads();
    for (uint32_t idx = threadIdx.x; idx < G * hd; idx += blockDim.x) {
        const uint32_t h = idx / hd, i = idx - h * hd;
        float M = neg_inf();
        for (uint32_t w = 0; w < kAttnWarps; ++w) M = fmaxf(M, wml[w * G + h].x);
        float sum = 0.f, L = 0.f;
        for (uint32_t w = 0; w < kAttnWarps; ++w) {
            const float2 ml = wml[w * G + h];
            if (ml.y == 0.f) continue;  // a warp that saw no key
            const float f = expf(ml.x - M);
            sum += wacc[(w * G + h) * hd + i] * f;
            L += ml.y * f;
        }
        const size_t pr = (static_cast<size_t>(t) * nh + h0 + h) * S + sp;
        part_acc[pr * hd + i] = sum;
        if (i == 0) part_ml[pr] = make_float2(M, L);
    }
}

// Merges the S splits of every (t, head), then applies the sigmoid output gate. grid (T, nh), blockDim 256,
// dynamic shared S floats for the split weights.
__global__ void k_attn_combine(const float2* __restrict__ part_ml, const float* __restrict__ part_acc,
                               const float* __restrict__ gate, uint32_t nh, uint32_t hd, uint32_t S,
                               float* __restrict__ out) {
    extern __shared__ float sm[];
    __shared__ float red[32];
    float* w = sm;
    const uint32_t t = blockIdx.x, h = blockIdx.y;
    const size_t base = (static_cast<size_t>(t) * nh + h) * S;
    float M = neg_inf();
    for (uint32_t s = threadIdx.x; s < S; s += blockDim.x)
        if (part_ml[base + s].y != 0.f) M = fmaxf(M, part_ml[base + s].x);
    M = block_max(M, red);
    float L = 0.f;
    for (uint32_t s = threadIdx.x; s < S; s += blockDim.x) {
        const float2 ml = part_ml[base + s];
        const float f = ml.y != 0.f ? expf(ml.x - M) : 0.f;
        w[s] = f;
        L += ml.y * f;
    }
    L = block_sum(L, red);  // its barriers also publish w
    const float inv = 1.f / L;
    const size_t row = (static_cast<size_t>(t) * nh + h) * hd;
    for (uint32_t i = threadIdx.x; i < hd; i += blockDim.x) {
        float acc = 0.f;
        for (uint32_t s = 0; s < S; ++s)
            if (w[s] != 0.f) acc += w[s] * part_acc[(base + s) * hd + i];
        out[row + i] = (acc * inv) * sigmoid(gate[row + i]);
    }
}

using AttnSplitFn = void (*)(const float*, const void*, const void*, const int32_t*, uint32_t, uint32_t, uint32_t,
                             float, uint32_t, float2*, float*);

template <typename KV>
AttnSplitFn pick_attn_split(uint32_t g) {
    switch (g) {
        case 1: return k_attn_split<KV, 1>;
        case 2: return k_attn_split<KV, 2>;
        case 3: return k_attn_split<KV, 3>;
        case 4: return k_attn_split<KV, 4>;
        case 5: return k_attn_split<KV, 5>;
        case 6: return k_attn_split<KV, 6>;
        case 7: return k_attn_split<KV, 7>;
        default: return k_attn_split<KV, 8>;  // load() refuses g > 8
    }
}

__global__ void k_silu_mul(float* __restrict__ a, const float* __restrict__ b, size_t n) {
    for (size_t i = blockIdx.x * static_cast<size_t>(blockDim.x) + threadIdx.x; i < n;
         i += static_cast<size_t>(gridDim.x) * blockDim.x)
        a[i] = silu(a[i]) * b[i];
}

__global__ void k_add(float* __restrict__ x, const float* __restrict__ y, size_t n) {
    for (size_t i = blockIdx.x * static_cast<size_t>(blockDim.x) + threadIdx.x; i < n;
         i += static_cast<size_t>(gridDim.x) * blockDim.x)
        x[i] += y[i];
}

// Greedy pick, lowest index on ties (torch.argmax); one block.
__global__ void k_argmax(const float* __restrict__ logits, uint32_t V, int32_t* __restrict__ out_id) {
    __shared__ float sb[32];
    __shared__ int32_t si[32];
    float best = neg_inf();
    int32_t idx = 0x7fffffff;
    for (uint32_t i = threadIdx.x; i < V; i += blockDim.x) {
        const float v = logits[i];
        if (v > best) {
            best = v;
            idx = static_cast<int32_t>(i);
        }
    }
    auto better = [](float b2, int32_t i2, float b1, int32_t i1) { return b2 > b1 || (b2 == b1 && i2 < i1); };
    for (int o = 16; o > 0; o >>= 1) {
        const float ob = __shfl_xor_sync(0xffffffffu, best, o);
        const int32_t oi = __shfl_xor_sync(0xffffffffu, idx, o);
        if (better(ob, oi, best, idx)) best = ob, idx = oi;
    }
    const uint32_t lane = threadIdx.x & 31, w = threadIdx.x >> 5, nw = blockDim.x >> 5;
    if (lane == 0) sb[w] = best, si[w] = idx;
    __syncthreads();
    if (w == 0) {
        best = lane < nw ? sb[lane] : neg_inf();
        idx = lane < nw ? si[lane] : 0x7fffffff;
        for (int o = 16; o > 0; o >>= 1) {
            const float ob = __shfl_xor_sync(0xffffffffu, best, o);
            const int32_t oi = __shfl_xor_sync(0xffffffffu, idx, o);
            if (better(ob, oi, best, idx)) best = ob, idx = oi;
        }
        if (lane == 0) out_id[0] = idx;
    }
}

__global__ void k_advance(int32_t* pos, int32_t n) {
    if (threadIdx.x == 0 && blockIdx.x == 0) pos[0] += n;
}

unsigned elem_blocks(size_t n) { return static_cast<unsigned>(std::min<size_t>((n + 255) / 256, 4096)); }

// ---------------------------------------------------------------- config helpers

const json::Value* member(const json::Value& o, const char* k) { return o.is_object() ? o.find(k) : nullptr; }

bool num(const json::Value* v, double& out) {
    if (!v || !v->is_number()) return false;
    out = v->is_int ? static_cast<double>(v->integer) : v->number;
    return true;
}

bool need_u32(const json::Value& tc, const char* k, uint32_t& out, std::string& err) {
    uint64_t v = 0;
    if (!json::get_u64(tc, k, v, err)) return (err += " (manifest text_config)"), false;
    if (v == 0 || v > 0xFFFFFFFFull) return (err = std::string("text_config.") + k + " out of range"), false;
    out = static_cast<uint32_t>(v);
    return true;
}

bool read_file(const std::string& path, std::string& out) {
    std::ifstream f(path, std::ios::binary);
    if (!f) return false;
    out.assign(std::istreambuf_iterator<char>(f), std::istreambuf_iterator<char>());
    return true;
}

bool eos_list(const json::Value* v, std::vector<int32_t>& out) {
    if (!v) return false;
    if (v->is_number() && v->is_int) return out.push_back(static_cast<int32_t>(v->integer)), true;
    if (!v->is_array()) return false;
    for (const auto& e : v->items)
        if (e.is_number() && e.is_int) out.push_back(static_cast<int32_t>(e.integer));
    return !out.empty();
}

}  // namespace

// ---------------------------------------------------------------- TextConfig

bool read_text_config(const Model& model, const std::string& config_path, TextConfig& c, std::string& err) {
    const json::Value* tc = model.manifest().find("text_config");
    if (!tc || !tc->is_object()) return (err = "manifest has no text_config"), false;
    if (!need_u32(*tc, "num_hidden_layers", c.layers, err) || !need_u32(*tc, "hidden_size", c.hidden, err) ||
        !need_u32(*tc, "intermediate_size", c.inter, err) || !need_u32(*tc, "vocab_size", c.vocab, err) ||
        !need_u32(*tc, "num_attention_heads", c.heads, err) || !need_u32(*tc, "num_key_value_heads", c.kv_heads, err) ||
        !need_u32(*tc, "head_dim", c.head_dim, err) || !need_u32(*tc, "linear_num_key_heads", c.lin_k_heads, err) ||
        !need_u32(*tc, "linear_num_value_heads", c.lin_v_heads, err) ||
        !need_u32(*tc, "linear_key_head_dim", c.lin_k_dim, err) ||
        !need_u32(*tc, "linear_value_head_dim", c.lin_v_dim, err) ||
        !need_u32(*tc, "linear_conv_kernel_dim", c.conv_k, err))
        return false;
    double eps = 0.0;
    if (!num(tc->find("rms_norm_eps"), eps) || !(eps > 0.0)) return (err = "text_config.rms_norm_eps missing"), false;
    c.eps = static_cast<float>(eps);
    const json::Value* lt = tc->find("layer_types");
    if (!lt || !lt->is_array() || lt->items.size() != c.layers)
        return (err = "text_config.layer_types missing or not one entry per layer"), false;
    c.full.clear();
    for (const auto& v : lt->items) {
        if (v.is_string() && v.str == "full_attention") c.full.push_back(1);
        else if (v.is_string() && v.str == "linear_attention") c.full.push_back(0);
        else return (err = "text_config.layer_types has an entry other than full_attention or linear_attention"), false;
    }

    // RoPE and EOS: the manifest first, then the hash checked config.json sidecar.
    auto rope_from = [&](const json::Value& o, double& theta, double& prf, std::string& type) {
        const json::Value* rp = member(o, "rope_parameters");
        const json::Value& src = rp && rp->is_object() ? *rp : o;
        if (!num(src.find("rope_theta"), theta)) return false;
        if (!num(src.find("partial_rotary_factor"), prf)) prf = 1.0;
        if (const json::Value* t = src.find("rope_type"); t && t->is_string()) type = t->str;
        return true;
    };
    std::string rope_type = "default";
    bool have_rope = rope_from(*tc, c.rope_theta, c.partial_rotary, rope_type);
    if (have_rope) c.rope_source = "manifest text_config";
    bool have_eos = eos_list(tc->find("eos_token_id"), c.eos);
    if (have_eos) c.eos_source = "manifest text_config";
    if ((!have_rope || !have_eos) && !config_path.empty()) {
        std::string want;
        if (const json::Value* e = member(model.manifest(), "ecqf"))
            if (const json::Value* p = member(*e, "provenance"))
                if (const json::Value* s = member(*p, "sidecar_sha256"))
                    if (const json::Value* h = member(*s, "config.json"); h && h->is_string()) want = h->str;
        std::string bytes;
        if (!read_file(config_path, bytes)) return (err = "cannot read config sidecar " + config_path), false;
        const auto dig = sha256(reinterpret_cast<const uint8_t*>(bytes.data()), bytes.size());
        const std::string got = hex(dig.data(), 32);
        if (want.empty()) return (err = "manifest records no sha256 for config.json; refusing an unverified sidecar"), false;
        if (got != want) return (err = "config.json sha256 " + got + " does not match the manifest " + want), false;
        json::Value cfg;
        if (!json::parse(bytes.data(), bytes.size(), cfg, err)) return (err = "config.json: " + err), false;
        const json::Value* ctc = member(cfg, "text_config");
        const json::Value& src = ctc && ctc->is_object() ? *ctc : cfg;
        if (!have_rope && rope_from(src, c.rope_theta, c.partial_rotary, rope_type)) {
            have_rope = true;
            c.rope_source = "config.json sidecar (sha256 matches the manifest)";
        }
        if (!have_eos && (eos_list(src.find("eos_token_id"), c.eos) || eos_list(cfg.find("eos_token_id"), c.eos))) {
            have_eos = true;
            c.eos_source = "config.json sidecar (sha256 matches the manifest)";
        }
    }
    if (!have_rope) return (err = "no rope_theta in the manifest text_config and no config.json sidecar"), false;
    if (rope_type != "default") return (err = "rope_type " + rope_type + " is not implemented"), false;
    if (!have_eos) c.eos_source = "none (generation stops only at the token limit)";
    const double rd = static_cast<double>(c.head_dim) * c.partial_rotary;
    c.rot_dim = static_cast<uint32_t>(rd);
    if (c.rot_dim == 0 || c.rot_dim % 2 || c.rot_dim > c.head_dim)
        return (err = "partial_rotary_factor gives an unusable rotary dim"), false;
    return true;
}

// ---------------------------------------------------------------- Engine

struct Engine::Layer {
    bool full = false;
    float* in_norm = nullptr;
    float* post_norm = nullptr;
    QLinear gate, up, down;
    // linear attention
    QLinear qkv, z, out;
    float *a_log = nullptr, *dt_bias = nullptr, *conv_w = nullptr, *wa = nullptr, *wb = nullptr, *gnorm = nullptr;
    float *S = nullptr, *conv_state = nullptr;
    // full attention
    QLinear qp, kp, vp, op;
    float *q_norm = nullptr, *k_norm = nullptr;
    void *kc = nullptr, *vc = nullptr;  // [max_ctx, nkv, hd], __half or float (EngineOptions::kv_f16)
};

Engine::Engine() = default;

Engine::~Engine() {
    if (graph_exec_) cudaGraphExecDestroy(graph_exec_);
    if (graph_) cudaGraphDestroy(graph_);
    layers_.clear();
    lm_head_.reset();
    for (void* p : allocs_) cudaFree(p);
    if (h_tok_) cudaFreeHost(h_tok_);
    if (stream_) cudaStreamDestroy(stream_);
}

template <typename T>
bool Engine::alloc(T*& p, size_t count, std::string& err, const char* what) {
    void* v = nullptr;
    const size_t bytes = std::max<size_t>(count, 1) * sizeof(T);
    const cudaError_t e = cudaMalloc(&v, bytes);
    if (e != cudaSuccess) return (err = cuda_error(what, e)), false;
    allocs_.push_back(v);
    dev_bytes_ += bytes;
    p = static_cast<T*>(v);
    return true;
}

bool Engine::upload_dense(const Model& m, const std::string& name, size_t expect, float*& dst, std::string& err) {
    const json::Value* mods = m.manifest().find("modules");
    const json::Value* md = mods ? mods->find(name) : nullptr;
    std::string type, tname;
    if (!md || !json::get_string(*md, "type", type, err) || type != "dense" ||
        !json::get_string(*md, "tensor", tname, err))
        return (err = "module " + name + " is missing or not dense"), false;
    const TensorInfo* t = m.tensor(tname);
    if (!t) return (err = "dense module " + name + " names missing tensor " + tname), false;
    const size_t n = t->nbytes / dtype_size(t->dtype);
    if (n != expect)
        return (err = "dense " + name + " has " + std::to_string(n) + " values, expected " + std::to_string(expect)),
               false;
    std::vector<float> h(n);
    const uint8_t* b = m.bytes(*t);
    if (t->dtype == DType::BF16) {
        for (size_t i = 0; i < n; ++i) {
            uint16_t u;
            std::memcpy(&u, b + 2 * i, 2);
            const uint32_t bits = static_cast<uint32_t>(u) << 16;
            std::memcpy(&h[i], &bits, 4);
        }
    } else if (t->dtype == DType::F16) {
        for (size_t i = 0; i < n; ++i) {
            __half_raw r;
            std::memcpy(&r.x, b + 2 * i, 2);
            h[i] = __half2float(__half(r));
        }
    } else if (t->dtype == DType::F32) {
        std::memcpy(h.data(), b, 4 * n);
    } else {
        return (err = "dense " + name + " has unsupported dtype " + dtype_name(t->dtype)), false;
    }
    if (!alloc(dst, n, err, name.c_str())) return false;
    const cudaError_t e = cudaMemcpy(dst, h.data(), 4 * n, cudaMemcpyHostToDevice);
    if (e != cudaSuccess) return (err = cuda_error("upload dense", e)), false;
    weight_bytes_ += t->nbytes;
    return true;
}

bool Engine::load(const Model& m, const TextConfig& cfg, const EngineOptions& opt, std::string& err) {
    model_ = &m;
    cfg_ = cfg;
    opt_ = opt;
    const TextConfig& c = cfg_;
    const uint32_t H = c.hidden, lk = c.lin_k_heads, lv = c.lin_v_heads, dk = c.lin_k_dim, dv = c.lin_v_dim;
    const uint32_t kd = lk * dk, vd = lv * dv, C = 2 * kd + vd;
    const uint32_t nh = c.heads, nkv = c.kv_heads, hd = c.head_dim;

    // Limits of these kernels, checked before any upload.
    if (opt_.max_chunk == 0 || opt_.max_chunk > 65535) return (err = "max_chunk must be 1..65535"), false;
    if (opt_.max_ctx == 0) return (err = "max_ctx must be positive"), false;
    if (hd % 32 || hd > 256) return (err = "head_dim must be a multiple of 32 and at most 256"), false;
    if (nkv == 0 || nh % nkv) return (err = "num_attention_heads is not a multiple of num_key_value_heads"), false;
    if (nh / nkv > 8) return (err = "more than 8 query heads per key head"), false;
    if (opt_.max_ctx > (1u << 30) / kAttnKeysPerSplit) return (err = "max_ctx is too large"), false;
    if (dk % 32 || dk / 32 > kMaxKeyChunks || dk > 1024)
        return (err = "linear_key_head_dim must be a multiple of 32 and at most 256"), false;
    if (dv % 32 || dv > 1024) return (err = "linear_value_head_dim must be a multiple of 32 and at most 1024"), false;
    if (lv % lk) return (err = "linear_num_value_heads is not a multiple of linear_num_key_heads"), false;
    if (c.conv_k < 2 || c.conv_k > kMaxConvK) return (err = "linear_conv_kernel_dim must be 2..8"), false;

    cudaError_t e = cudaStreamCreateWithFlags(&stream_, cudaStreamNonBlocking);
    if (e != cudaSuccess) return (err = cuda_error("stream", e)), false;
    e = cudaMallocHost(reinterpret_cast<void**>(&h_tok_), sizeof(int32_t));
    if (e != cudaSuccess) return (err = cuda_error("pinned slot", e)), false;

    // Embedding
    {
        const json::Value* mods = m.manifest().find("modules");
        const json::Value* md = mods ? mods->find("model.embed_tokens") : nullptr;
        std::string type, qn, sn;
        if (!md || !json::get_string(*md, "type", type, err) || type != "int8_embedding" ||
            !json::get_string(*md, "weight_q", qn, err) || !json::get_string(*md, "weight_scale", sn, err))
            return (err = "model.embed_tokens is missing or not int8_embedding"), false;
        const TensorInfo* tq = m.tensor(qn);
        const TensorInfo* ts = m.tensor(sn);
        if (!tq || !ts || tq->dtype != DType::I8 || ts->dtype != DType::F16 ||
            tq->nbytes != static_cast<uint64_t>(c.vocab) * H || ts->nbytes != 2ull * c.vocab)
            return (err = "embedding tensors do not match vocab x hidden"), false;
        if (!alloc(d_embed_q_, tq->nbytes, err, "embed q") || !alloc(d_embed_s_, c.vocab, err, "embed scale"))
            return false;
        e = cudaMemcpy(d_embed_q_, m.bytes(*tq), tq->nbytes, cudaMemcpyHostToDevice);
        if (e == cudaSuccess) e = cudaMemcpy(d_embed_s_, m.bytes(*ts), ts->nbytes, cudaMemcpyHostToDevice);
        if (e != cudaSuccess) return (err = cuda_error("upload embedding", e)), false;
        weight_bytes_ += tq->nbytes + ts->nbytes;
    }

    uint32_t max_in = 0, max_groups = 0;
    auto kv_alloc = [&](void*& p, const char* what) {
        const size_t count = static_cast<size_t>(opt_.max_ctx) * nkv * hd;
        if (opt_.kv_f16) {
            __half* h = nullptr;
            if (!alloc(h, count, err, what)) return false;
            p = h;
        } else {
            float* f = nullptr;
            if (!alloc(f, count, err, what)) return false;
            p = f;
        }
        return true;
    };
    auto ql = [&](QLinear& q, const std::string& name, uint32_t out, uint32_t in) {
        const QLinearDesc* d = m.qlinear(name);
        if (!d) return (err = "missing qlinear " + name), false;
        if (d->out != out || d->in != in)
            return (err = name + " is " + std::to_string(d->out) + "x" + std::to_string(d->in) + ", text_config implies " +
                          std::to_string(out) + "x" + std::to_string(in)),
                   false;
        if (!q.load(m, *d, err)) return (err = name + ": " + err), false;
        qmap_[name] = &q;
        max_in = std::max(max_in, d->in);
        max_groups = std::max(max_groups, d->in / d->group_size);
        weight_bytes_ += q.weight_bytes();
        dev_bytes_ += q.weight_bytes() + (d->in / 8) + (d->theta ? d->theta->nbytes : 0);  // + signs and plate
        return true;
    };

    for (uint32_t i = 0; i < c.layers; ++i) {
        auto L = std::make_unique<Layer>();
        L->full = c.full[i] != 0;
        const std::string p = "model.layers." + std::to_string(i) + ".";
        if (!upload_dense(m, p + "input_layernorm.weight", H, L->in_norm, err) ||
            !upload_dense(m, p + "post_attention_layernorm.weight", H, L->post_norm, err) ||
            !ql(L->gate, p + "mlp.gate_proj", c.inter, H) || !ql(L->up, p + "mlp.up_proj", c.inter, H) ||
            !ql(L->down, p + "mlp.down_proj", H, c.inter))
            return false;
        if (L->full) {
            const std::string a = p + "self_attn.";
            if (!ql(L->qp, a + "q_proj", nh * 2 * hd, H) || !ql(L->kp, a + "k_proj", nkv * hd, H) ||
                !ql(L->vp, a + "v_proj", nkv * hd, H) || !ql(L->op, a + "o_proj", H, nh * hd) ||
                !upload_dense(m, a + "q_norm.weight", hd, L->q_norm, err) ||
                !upload_dense(m, a + "k_norm.weight", hd, L->k_norm, err) ||
                !kv_alloc(L->kc, "k cache") || !kv_alloc(L->vc, "v cache"))
                return false;
        } else {
            const std::string a = p + "linear_attn.";
            if (!ql(L->qkv, a + "in_proj_qkv", C, H) || !ql(L->z, a + "in_proj_z", vd, H) ||
                !ql(L->out, a + "out_proj", H, vd) || !upload_dense(m, a + "A_log", lv, L->a_log, err) ||
                !upload_dense(m, a + "dt_bias", lv, L->dt_bias, err) ||
                !upload_dense(m, a + "conv1d.weight", static_cast<size_t>(C) * c.conv_k, L->conv_w, err) ||
                !upload_dense(m, a + "in_proj_a.weight", static_cast<size_t>(lv) * H, L->wa, err) ||
                !upload_dense(m, a + "in_proj_b.weight", static_cast<size_t>(lv) * H, L->wb, err) ||
                !upload_dense(m, a + "norm.weight", dv, L->gnorm, err) ||
                !alloc(L->S, static_cast<size_t>(lv) * dv * dk, err, "delta state") ||
                !alloc(L->conv_state, static_cast<size_t>(c.conv_k - 1) * C, err, "conv state"))
                return false;
        }
        layers_.push_back(std::move(L));
    }
    if (!upload_dense(m, "model.norm.weight", H, d_final_norm_, err)) return false;
    lm_head_ = std::make_unique<QLinear>();
    if (!ql(*lm_head_, "lm_head", c.vocab, H)) return false;

    // RoPE inverse frequencies, f32 as torch computes them: 1 / theta^(float(2i) / rot).
    {
        std::vector<float> inv(c.rot_dim / 2);
        for (uint32_t i = 0; i < c.rot_dim / 2; ++i) {
            const float ex = static_cast<float>(2 * i) / static_cast<float>(c.rot_dim);
            inv[i] = 1.0f / std::pow(static_cast<float>(c.rope_theta), ex);
        }
        if (!alloc(d_inv_freq_, inv.size(), err, "inv_freq")) return false;
        e = cudaMemcpy(d_inv_freq_, inv.data(), 4 * inv.size(), cudaMemcpyHostToDevice);
        if (e != cudaSuccess) return (err = cuda_error("upload inv_freq", e)), false;
    }

    const size_t T = opt_.max_chunk;
    const size_t W = std::max({static_cast<size_t>(C), static_cast<size_t>(nh) * 2 * hd, static_cast<size_t>(c.inter),
                               static_cast<size_t>(vd), static_cast<size_t>(H)});
    logits_rows_ = 0;
    if (!alloc(d_x_, T * H, err, "x") || !alloc(d_h_, T * H, err, "h") || !alloc(d_a_, T * W, err, "a") ||
        !alloc(d_b_, T * W, err, "b") || !alloc(d_c_, T * W, err, "c") || !alloc(d_d_, T * W, err, "d") ||
        !alloc(d_e_, T * W, err, "e") ||
        !alloc(d_g_, T * lv, err, "g") || !alloc(d_beta_, T * lv, err, "beta") ||
        !alloc(d_xr_, T * max_in, err, "qlinear xr") || !alloc(d_xsum_, T * max_groups, err, "qlinear xsum") ||
        !alloc(d_logits_, (opt_.all_logits ? T : 1) * static_cast<size_t>(c.vocab), err, "logits") ||
        !alloc(d_ids_, T, err, "ids") || !alloc(d_pos_, 1, err, "pos"))
        return false;

    // Split attention: decode uses a fixed split grid over max_ctx (the captured graph replays it at every position),
    // prefill picks at most kAttnPrefillSplits splits from the host position. Partials are sized for both.
    const uint32_t g = nh / nkv;
    attn_split_ = opt_.kv_f16 ? pick_attn_split<__half>(g) : pick_attn_split<float>(g);
    attn_split_smem_ = static_cast<size_t>(g) * hd * (1 + kAttnWarps) * sizeof(float) + kAttnWarps * g * sizeof(float2);
    attn_dec_splits_ = (opt_.max_ctx + kAttnKeysPerSplit - 1) / kAttnKeysPerSplit;
    e = cudaFuncSetAttribute(reinterpret_cast<const void*>(attn_split_), cudaFuncAttributeMaxDynamicSharedMemorySize,
                             static_cast<int>(attn_split_smem_));
    if (e != cudaSuccess) return (err = cuda_error("attention smem attribute", e)), false;
    const size_t part_rows = std::max(T * nh * kAttnPrefillSplits, static_cast<size_t>(nh) * attn_dec_splits_);
    if (!alloc(d_part_ml_, part_rows, err, "attention split stats") ||
        !alloc(d_part_acc_, part_rows * hd, err, "attention split sums"))
        return false;
    return reset(err);
}

bool Engine::reset(std::string& err) {
    const TextConfig& c = cfg_;
    const size_t C = 2ull * c.lin_k_heads * c.lin_k_dim + static_cast<size_t>(c.lin_v_heads) * c.lin_v_dim;
    for (auto& L : layers_) {
        if (L->full) continue;
        cudaMemsetAsync(L->S, 0, sizeof(float) * c.lin_v_heads * c.lin_v_dim * c.lin_k_dim, stream_);
        cudaMemsetAsync(L->conv_state, 0, sizeof(float) * (c.conv_k - 1) * C, stream_);
    }
    cudaMemsetAsync(d_pos_, 0, sizeof(int32_t), stream_);
    host_pos_ = 0;
    const cudaError_t e = cudaStreamSynchronize(stream_);
    if (e != cudaSuccess) return (err = cuda_error("reset", e)), false;
    return true;
}

bool Engine::qmv(QLinear& q, const float* x, uint32_t n, float* y, std::string& err) {
    if (!q.forward(x, n, y, d_xr_, d_xsum_, stream_, err)) return (err = q.desc().name + ": " + err), false;
    return true;
}

bool Engine::dump_rows(const DumpSink* dump, const std::string& tag, const float* d, size_t count, std::string& err) {
    if (!dump || !dump->enabled()) return true;
    std::vector<float> h(count);
    const cudaError_t e = cudaMemcpyAsync(h.data(), d, count * sizeof(float), cudaMemcpyDeviceToHost, stream_);
    if (e != cudaSuccess || cudaStreamSynchronize(stream_) != cudaSuccess)
        return (err = cuda_error("dump copy", e != cudaSuccess ? e : cudaGetLastError())), false;
    const std::string path = dump->dir + "/" + tag + ".f32";
    std::FILE* f = std::fopen(path.c_str(), "ab");
    if (!f) return (err = "cannot open dump file " + path), false;
    const size_t wrote = std::fwrite(h.data(), sizeof(float), count, f);
    std::fclose(f);
    if (wrote != count) return (err = "short write to " + path), false;
    return true;
}

bool Engine::run_linear(Layer& L, uint32_t n, std::string& err) {
    const TextConfig& c = cfg_;
    const uint32_t lk = c.lin_k_heads, lv = c.lin_v_heads, dk = c.lin_k_dim, dv = c.lin_v_dim;
    const uint32_t C = 2 * lk * dk + lv * dv;
    if (!qmv(L.qkv, d_h_, n, d_a_, err) || !qmv(L.z, d_h_, n, d_b_, err)) return false;
    k_lin_gates<<<dim3(lv, n), 256, 0, stream_>>>(d_h_, L.wa, L.wb, L.a_log, L.dt_bias, c.hidden, lv, d_g_, d_beta_);
    k_conv_silu<<<(C + 255) / 256, 256, 0, stream_>>>(d_a_, L.conv_state, L.conv_w, C, c.conv_k, n, d_c_);
    const float qscale = static_cast<float>(1.0 / std::sqrt(static_cast<double>(dk)));
    k_l2norm_qk<<<dim3(n, 2 * lk), dk, 0, stream_>>>(d_c_, C, lk, dk, qscale);
    k_delta_rule<<<(lv * dv + kDeltaWarps - 1) / kDeltaWarps, 32 * kDeltaWarps, 0, stream_>>>(d_c_, d_g_, d_beta_, L.S, n,
                                                                                           C, lk, lv, dk, dv, d_d_);
    k_gated_norm<<<n * lv, dv, 0, stream_>>>(d_d_, d_b_, L.gnorm, dv, c.eps);
    return qmv(L.out, d_d_, n, d_a_, err);  // mixer output in d_a_
}

bool Engine::run_full(Layer& L, uint32_t n, std::string& err) {
    const TextConfig& c = cfg_;
    const uint32_t nh = c.heads, nkv = c.kv_heads, hd = c.head_dim;
    // q_proj [query | gate] per head in d_a_, k in d_b_, v in d_c_; prep writes q to d_d_, the gate to d_e_ and K, V
    // to the cache; attention output goes to d_b_ (k is in the cache by then); o_proj leaves the mixer output in d_a_.
    if (!qmv(L.qp, d_h_, n, d_a_, err) || !qmv(L.kp, d_h_, n, d_b_, err) || !qmv(L.vp, d_h_, n, d_c_, err))
        return false;
    const dim3 pgrid(n, nh + nkv);
    const size_t psmem = (hd + 32) * sizeof(float);
    if (opt_.kv_f16)
        k_attn_prep<__half><<<pgrid, hd, psmem, stream_>>>(d_a_, d_b_, d_c_, L.q_norm, L.k_norm, d_inv_freq_, d_pos_, nh,
                                                           nkv, hd, c.rot_dim, c.eps, d_d_, d_e_, L.kc, L.vc);
    else
        k_attn_prep<float><<<pgrid, hd, psmem, stream_>>>(d_a_, d_b_, d_c_, L.q_norm, L.k_norm, d_inv_freq_, d_pos_, nh,
                                                          nkv, hd, c.rot_dim, c.eps, d_d_, d_e_, L.kc, L.vc);
    const float scale = static_cast<float>(1.0 / std::sqrt(static_cast<double>(hd)));
    // One token (decode, also inside the captured graph) uses the fixed split grid; a prefill pass knows its last
    // position on the host (host_pos_ is the pass start here) and splits only the keys it can see.
    uint32_t S = attn_dec_splits_, kps = kAttnKeysPerSplit;
    if (n > 1) {
        const uint32_t nk = host_pos_ + n;
        S = std::min<uint32_t>(kAttnPrefillSplits, (nk + kAttnKeysPerSplit - 1) / kAttnKeysPerSplit);
        kps = (nk + S - 1) / S;
    }
    attn_split_<<<dim3(n, nkv, S), kAttnWarps * 32, attn_split_smem_, stream_>>>(
        d_d_, L.kc, L.vc, d_pos_, nh, nkv, hd, scale, kps, d_part_ml_, d_part_acc_);
    k_attn_combine<<<dim3(n, nh), 256, S * sizeof(float), stream_>>>(d_part_ml_, d_part_acc_, d_e_, nh, hd, S, d_b_);
    return qmv(L.op, d_b_, n, d_a_, err);
}

bool Engine::forward(uint32_t n, bool need_logits, const DumpSink* dump, std::string& err) {
    const TextConfig& c = cfg_;
    const uint32_t H = c.hidden;
    const size_t nH = static_cast<size_t>(n) * H;
    const std::string pre = dump ? dump->prefix : std::string();
    k_embed<<<dim3((H + 255) / 256, n), 256, 0, stream_>>>(d_embed_q_, reinterpret_cast<const __half*>(d_embed_s_),
                                                         d_ids_, H, d_x_);
    if (!dump_rows(dump, pre + "embed", d_x_, nH, err)) return false;
    char tag[32];
    for (uint32_t i = 0; i < c.layers; ++i) {
        Layer& L = *layers_[i];
        k_rmsnorm1p<<<n, 1024, 0, stream_>>>(d_x_, L.in_norm, H, c.eps, d_h_);
        if (!(L.full ? run_full(L, n, err) : run_linear(L, n, err))) return false;
        k_add<<<elem_blocks(nH), 256, 0, stream_>>>(d_x_, d_a_, nH);
        std::snprintf(tag, sizeof(tag), "L%02u_mix", i);
        if (!dump_rows(dump, pre + tag, d_x_, nH, err)) return false;
        k_rmsnorm1p<<<n, 1024, 0, stream_>>>(d_x_, L.post_norm, H, c.eps, d_h_);
        if (!run_mlp(L, n, err)) return false;
        k_add<<<elem_blocks(nH), 256, 0, stream_>>>(d_x_, d_c_, nH);
        std::snprintf(tag, sizeof(tag), "L%02u_out", i);
        if (!dump_rows(dump, pre + tag, d_x_, nH, err)) return false;
    }
    if (need_logits) {
        const uint32_t rows = opt_.all_logits ? n : 1;
        const float* src = d_x_ + static_cast<size_t>(n - rows) * H;
        k_rmsnorm1p<<<rows, 1024, 0, stream_>>>(src, d_final_norm_, H, c.eps, d_h_);
        if (!dump_rows(dump, pre + "norm", d_h_, static_cast<size_t>(rows) * H, err)) return false;
        if (!qmv(*lm_head_, d_h_, rows, d_logits_, err)) return false;
        if (!dump_rows(dump, pre + "logits", d_logits_, static_cast<size_t>(rows) * c.vocab, err)) return false;
        k_argmax<<<1, 1024, 0, stream_>>>(d_logits_ + static_cast<size_t>(rows - 1) * c.vocab, c.vocab, d_ids_);
        logits_rows_ = rows;
    }
    k_advance<<<1, 32, 0, stream_>>>(d_pos_, static_cast<int32_t>(n));
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) return (err = cuda_error("forward launch", e)), false;
    return true;
}

bool Engine::prefill(const std::vector<int32_t>& ids, const DumpSink* dump, std::string& err) {
    if (ids.empty()) return (err = "no prompt ids"), false;
    if (host_pos_ + ids.size() > opt_.max_ctx)
        return (err = "prompt of " + std::to_string(ids.size()) + " tokens at position " + std::to_string(host_pos_) +
                      " exceeds max_ctx " + std::to_string(opt_.max_ctx)),
               false;
    for (int32_t id : ids)
        if (id < 0 || static_cast<uint32_t>(id) >= cfg_.vocab)
            return (err = "token id " + std::to_string(id) + " outside the vocabulary"), false;
    for (size_t off = 0; off < ids.size(); off += opt_.max_chunk) {
        const uint32_t n = static_cast<uint32_t>(std::min<size_t>(opt_.max_chunk, ids.size() - off));
        const bool last = off + n == ids.size();
        cudaError_t e = cudaMemcpyAsync(d_ids_, ids.data() + off, sizeof(int32_t) * n, cudaMemcpyHostToDevice, stream_);
        if (e != cudaSuccess) return (err = cuda_error("upload ids", e)), false;
        if (!forward(n, last || opt_.all_logits, dump, err)) return false;
        host_pos_ += n;
    }
    const cudaError_t e = cudaStreamSynchronize(stream_);
    if (e != cudaSuccess) return (err = cuda_error("prefill", e)), false;
    return true;
}

bool Engine::decode_step(bool use_graph, const DumpSink* dump, std::string& err) {
    if (host_pos_ + 1 > opt_.max_ctx) return (err = "context is full at max_ctx " + std::to_string(opt_.max_ctx)), false;
    if (use_graph && !(dump && dump->enabled())) {
        if (!graph_exec_) {
            cudaError_t e = cudaStreamBeginCapture(stream_, cudaStreamCaptureModeThreadLocal);
            if (e != cudaSuccess) return (err = cuda_error("begin capture", e)), false;
            const bool ok = forward(1, true, nullptr, err);
            cudaGraph_t g = nullptr;
            e = cudaStreamEndCapture(stream_, &g);
            if (!ok) {
                if (g) cudaGraphDestroy(g);
                return false;
            }
            if (e != cudaSuccess) return (err = cuda_error("end capture", e)), false;
            graph_ = g;
            e = cudaGraphInstantiate(&graph_exec_, graph_, 0);
            if (e != cudaSuccess) return (err = cuda_error("instantiate graph", e)), false;
        }
        const cudaError_t e = cudaGraphLaunch(graph_exec_, stream_);
        if (e != cudaSuccess) return (err = cuda_error("graph launch", e)), false;
    } else if (!forward(1, true, dump, err)) {
        return false;
    }
    host_pos_ += 1;
    return true;
}

bool Engine::last_token(int32_t& id, std::string& err) {
    cudaError_t e = cudaMemcpyAsync(h_tok_, d_ids_, sizeof(int32_t), cudaMemcpyDeviceToHost, stream_);
    if (e == cudaSuccess) e = cudaStreamSynchronize(stream_);
    if (e != cudaSuccess) return (err = cuda_error("read token", e)), false;
    id = *h_tok_;
    return true;
}

bool Engine::last_logits(std::vector<float>& out, std::string& err) {
    out.resize(cfg_.vocab);
    return copy_last_logits(out.data(), err);
}

bool Engine::copy_last_logits(float* dst, std::string& err) {
    if (!logits_rows_) return (err = "no logits yet"), false;
    cudaError_t e = cudaMemcpyAsync(dst, d_logits_ + static_cast<size_t>(logits_rows_ - 1) * cfg_.vocab,
                                    sizeof(float) * cfg_.vocab, cudaMemcpyDeviceToHost, stream_);
    if (e == cudaSuccess) e = cudaStreamSynchronize(stream_);
    if (e != cudaSuccess) return (err = cuda_error("read logits", e)), false;
    return true;
}

bool Engine::set_token(int32_t id, std::string& err) {
    if (id < 0 || static_cast<uint32_t>(id) >= cfg_.vocab)
        return (err = "token id " + std::to_string(id) + " outside the vocabulary"), false;
    // From pageable memory the call returns once id is staged, so the local may go out of scope.
    const cudaError_t e = cudaMemcpyAsync(d_ids_, &id, sizeof(int32_t), cudaMemcpyHostToDevice, stream_);
    if (e != cudaSuccess) return (err = cuda_error("set token", e)), false;
    return true;
}

void Engine::drop_graph() {
    if (graph_exec_) cudaGraphExecDestroy(graph_exec_);
    if (graph_) cudaGraphDestroy(graph_);
    graph_exec_ = nullptr;
    graph_ = nullptr;
}

// Builds every module's stage list first and changes nothing unless all of them are valid, so a refused stack leaves
// the previous one running. The captured decode graph holds the old stage counts, strides and angle pointers by value
// in its kernel parameters, so it is dropped and captured again on the next decode step.
bool Engine::apply_cartridges(const std::vector<Cartridge>& stack, std::string& err) {
    struct Plan {
        QLinear* q;
        bool base;
        std::vector<float> theta;
        std::vector<uint32_t> strides;
    };
    std::vector<Plan> plan;
    for (auto& [name, q] : qmap_) {
        if (!q->has_plate()) continue;
        std::vector<const std::vector<float>*> deltas;
        for (const Cartridge& c : stack)
            if (auto it = c.plates.find(name); it != c.plates.end()) deltas.push_back(&it->second.delta);
        Plan p{q, deltas.empty(), {}, {}};
        if (!p.base && !stack_stages(q->base_theta().data(), q->desc().strides, q->desc().in / 2, deltas, p.theta,
                                     p.strides, err))
            return (err = name + ": " + err), false;
        plan.push_back(std::move(p));
    }
    const cudaError_t se = cudaStreamSynchronize(stream_);
    if (se != cudaSuccess) return (err = cuda_error("sync before cartridge swap", se)), false;
    for (Plan& p : plan) {
        if (p.base)
            p.q->clear_stages();
        else if (!p.q->set_stages(p.theta, p.strides, err))
            return false;
    }
    drop_graph();
    return reset(err);
}

long Engine::load_cartridge(const std::string& path, std::string& err) {
    if (!model_) return (err = "engine not loaded"), -1;
    Cartridge c;
    if (!read_cartridge(path, *model_, c, err)) return -1;
    const long n = static_cast<long>(c.plates.size());
    std::vector<Cartridge> next;
    next.push_back(std::move(c));
    if (!apply_cartridges(next, err)) {
        std::string ignored;
        apply_cartridges(cartridges_, ignored);
        return -1;
    }
    cartridges_ = std::move(next);
    return n;
}

long Engine::add_cartridge(const std::string& path, std::string& err) {
    if (!model_) return (err = "engine not loaded"), -1;
    Cartridge c;
    if (!read_cartridge(path, *model_, c, err)) return -1;
    const long n = static_cast<long>(c.plates.size());
    std::vector<Cartridge> next = cartridges_;
    next.push_back(std::move(c));
    if (!apply_cartridges(next, err)) {
        std::string ignored;
        apply_cartridges(cartridges_, ignored);
        return -1;
    }
    cartridges_ = std::move(next);
    return n;
}

long Engine::clear_cartridges(std::string& err) {
    if (!apply_cartridges({}, err)) return -1;
    cartridges_.clear();
    return 0;
}

std::string Engine::cartridge_label() const {
    std::string s;
    for (const Cartridge& c : cartridges_) s += (s.empty() ? "" : " + ") + c.name;
    return s.empty() ? "none" : s;
}

uint32_t Engine::max_stage_count() const {
    uint32_t m = 0;
    for (const auto& [name, q] : qmap_)
        if (q->has_plate()) m = std::max(m, q->stage_count());
    return m;
}

bool Engine::run_mlp(Layer& L, uint32_t n, std::string& err) {
    if (!qmv(L.gate, d_h_, n, d_a_, err) || !qmv(L.up, d_h_, n, d_b_, err)) return false;
    const size_t cnt = static_cast<size_t>(n) * cfg_.inter;
    k_silu_mul<<<elem_blocks(cnt), 256, 0, stream_>>>(d_a_, d_b_, cnt);
    return qmv(L.down, d_a_, n, d_c_, err);  // MLP output in d_c_
}

}  // namespace ecq::cuda
