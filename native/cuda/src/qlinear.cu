#include "qlinear.cuh"

#include <cuda_fp16.h>

#include <algorithm>
#include <cmath>
#include <cstring>

namespace ecq::cuda {

namespace {

constexpr int kRotateThreads = 256;
constexpr int kRowsPerBlock = 8;  // warps per block; one output row per warp, R rows in ecq_qmv1

struct RotParams {
    uint32_t in;
    uint32_t block;
    uint32_t group;
    uint32_t nstages;
    uint32_t strides[kMaxStages];
    float inv_sqrt_block;
    int plate;
};

struct QmvParams {
    uint32_t out;
    uint32_t in;
    uint32_t words_per_row;
    uint32_t groups;            // in / group_size
    uint32_t chunks_per_group;  // group_size / 32
    uint32_t n_tokens;
};

// grid (in / B, n_tokens); one thread block rotates one Hadamard block of one token in shared memory.
__global__ void ecq_rotate(const float* __restrict__ x, const uint8_t* __restrict__ signs,
                           const float* __restrict__ theta, RotParams p, float* __restrict__ xr,
                           float* __restrict__ xsum) {
    extern __shared__ float buf[];
    const uint32_t B = p.block;
    const uint32_t base = blockIdx.x * B;
    const uint32_t tok = blockIdx.y;
    const float* xrow = x + static_cast<size_t>(tok) * p.in;

    for (uint32_t i = threadIdx.x; i < B; i += blockDim.x) {
        const uint32_t gi = base + i;
        const float v = xrow[gi];
        buf[i] = ((signs[gi >> 3] >> (gi & 7)) & 1u) ? -v : v;
    }
    __syncthreads();

    // Unnormalized Sylvester FWHT: out[j] = sum_i in[i] * (-1)^popcount(i & j), i.e. v @ H_B * sqrt(B).
    for (uint32_t h = 1; h < B; h <<= 1) {
        for (uint32_t k = threadIdx.x; k < B / 2; k += blockDim.x) {
            const uint32_t i = (k / h) * (2 * h) + (k % h);
            const float a = buf[i];
            const float b = buf[i + h];
            buf[i] = a + b;
            buf[i + h] = a - b;
        }
        __syncthreads();
    }
    for (uint32_t i = threadIdx.x; i < B; i += blockDim.x) buf[i] *= p.inv_sqrt_block;
    __syncthreads();

    if (p.plate) {
        const uint32_t half_in = p.in / 2;
        for (uint32_t s = 0; s < p.nstages; ++s) {
            const uint32_t t = p.strides[s];
            const float* th = theta + static_cast<size_t>(s) * half_in;
            for (uint32_t k = threadIdx.x; k < B / 2; k += blockDim.x) {
                const uint32_t u = k % t;
                const uint32_t i = (k / t) * (2 * t) + u;
                const uint32_t g = (base + i) / (2 * t);
                float sn, cs;
                sincosf(th[g * t + u], &sn, &cs);
                const float a = buf[i];
                const float b = buf[i + t];
                buf[i] = cs * a - sn * b;
                buf[i + t] = sn * a + cs * b;
            }
            __syncthreads();
        }
    }

    float* xo = xr + static_cast<size_t>(tok) * p.in + base;
    for (uint32_t i = threadIdx.x; i < B; i += blockDim.x) xo[i] = buf[i];

    const uint32_t lane = threadIdx.x & 31;
    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t nwarps = blockDim.x >> 5;
    const uint32_t groups_here = B / p.group;
    for (uint32_t gl = warp; gl < groups_here; gl += nwarps) {
        float acc = 0.f;
        for (uint32_t i = lane; i < p.group; i += 32) acc += buf[gl * p.group + i];
        for (int off = 16; off > 0; off >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, off);
        if (lane == 0) xsum[static_cast<size_t>(tok) * (p.in / p.group) + base / p.group + gl] = acc;
    }
}

// Exact small integer to float without the int to float unit: 2^23 + v has v in its mantissa, then subtract 2^23.
__device__ __forceinline__ float small_u2f(uint32_t v) { return __uint_as_float(0x4B000000u | v) - 8388608.f; }

// Unpacks 32 consecutive columns from their packed words (spec section 5.1).
template <int BITS>
__device__ __forceinline__ void unpack32(const uint32_t* __restrict__ row, uint32_t chunk, float q[32]) {
    if constexpr (BITS == 4) {
        const uint4 w = reinterpret_cast<const uint4*>(row)[chunk];
        const uint32_t ws[4] = {w.x, w.y, w.z, w.w};
#pragma unroll
        for (int k = 0; k < 4; ++k)
#pragma unroll
            for (int j = 0; j < 8; ++j) q[8 * k + j] = small_u2f((ws[k] >> (4 * j)) & 0xFu);
    } else {
        // Column j of a 32-column chunk is bits [3j, 3j+3) of w0 | w1 << 32 | w2 << 64.
        const uint32_t w0 = row[3 * chunk], w1 = row[3 * chunk + 1], w2 = row[3 * chunk + 2];
        const uint64_t lo = static_cast<uint64_t>(w0) | (static_cast<uint64_t>(w1) << 32);   // bits 0..63
        const uint64_t mid = static_cast<uint64_t>(w1) | (static_cast<uint64_t>(w2) << 32);  // bits 32..95
#pragma unroll
        for (int j = 0; j < 32; ++j)
            q[j] = small_u2f(static_cast<uint32_t>(j <= 10 ? (lo >> (3 * j)) & 7u : (mid >> (3 * j - 32)) & 7u));
    }
}

template <int BITS>
__global__ void ecq_qmv(const uint32_t* __restrict__ qweight, const __half* __restrict__ scales,
                        const __half* __restrict__ zeros, const float* __restrict__ xr,
                        const float* __restrict__ xsum, QmvParams p, float* __restrict__ y) {
    const uint32_t lane = threadIdx.x & 31;
    const uint32_t row = blockIdx.x * kRowsPerBlock + (threadIdx.x >> 5);
    if (row >= p.out) return;
    const uint32_t* wrow = qweight + static_cast<size_t>(row) * p.words_per_row;
    const __half* srow = scales + static_cast<size_t>(row) * p.groups;
    const __half* zrow = zeros + static_cast<size_t>(row) * p.groups;
    const uint32_t chunks = p.in / 32;

    for (uint32_t t0 = 0; t0 < p.n_tokens; t0 += kTokenTile) {
        const uint32_t nt = min(kTokenTile, p.n_tokens - t0);
        float acc[kTokenTile] = {};
        for (uint32_t c = lane; c < chunks; c += 32) {
            float q[32];
            unpack32<BITS>(wrow, c, q);
            const uint32_t g = c / p.chunks_per_group;
            const float sc = __half2float(srow[g]);
            const bool first_in_group = (c % p.chunks_per_group) == 0;
            const float zr = first_in_group ? __half2float(zrow[g]) : 0.f;
#pragma unroll
            for (uint32_t tt = 0; tt < kTokenTile; ++tt) {
                if (tt >= nt) break;
                const float4* xv = reinterpret_cast<const float4*>(xr + static_cast<size_t>(t0 + tt) * p.in + c * 32);
                float d = 0.f;
#pragma unroll
                for (int k = 0; k < 8; ++k) {
                    const float4 v = xv[k];
                    d += q[4 * k] * v.x + q[4 * k + 1] * v.y + q[4 * k + 2] * v.z + q[4 * k + 3] * v.w;
                }
                acc[tt] += sc * d;
                if (first_in_group) acc[tt] += zr * xsum[static_cast<size_t>(t0 + tt) * p.groups + g];
            }
        }
#pragma unroll
        for (uint32_t tt = 0; tt < kTokenTile; ++tt) {
            float v = acc[tt];
            for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
            if (lane == 0 && tt < nt) y[static_cast<size_t>(t0 + tt) * p.out + row] = v;
        }
    }
}

// One token (decode): a warp computes R consecutive rows, so each 32 column chunk of x is loaded once and used R
// times instead of once per row. Per row the arithmetic is the same sequence as ecq_qmv.
template <int BITS, int R>
__global__ void ecq_qmv1(const uint32_t* __restrict__ qweight, const __half* __restrict__ scales,
                         const __half* __restrict__ zeros, const float* __restrict__ xr,
                         const float* __restrict__ xsum, QmvParams p, float* __restrict__ y) {
    const uint32_t lane = threadIdx.x & 31;
    const uint32_t row0 = (blockIdx.x * kRowsPerBlock + (threadIdx.x >> 5)) * R;
    if (row0 >= p.out) return;
    const uint32_t chunks = p.in / 32;
    float acc[R] = {};
    for (uint32_t c = lane; c < chunks; c += 32) {
        float xv[32];
        const float4* xp = reinterpret_cast<const float4*>(xr + static_cast<size_t>(c) * 32);
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            const float4 v = xp[k];
            xv[4 * k] = v.x;
            xv[4 * k + 1] = v.y;
            xv[4 * k + 2] = v.z;
            xv[4 * k + 3] = v.w;
        }
        const uint32_t g = c / p.chunks_per_group;
        const bool first_in_group = (c % p.chunks_per_group) == 0;
        const float xs = first_in_group ? xsum[g] : 0.f;
#pragma unroll
        for (int r = 0; r < R; ++r) {
            const uint32_t row = row0 + r;
            if (row >= p.out) break;
            float q[32];
            unpack32<BITS>(qweight + static_cast<size_t>(row) * p.words_per_row, c, q);
            const float sc = __half2float(scales[static_cast<size_t>(row) * p.groups + g]);
            float d = 0.f;
#pragma unroll
            for (int k = 0; k < 8; ++k)
                d += q[4 * k] * xv[4 * k] + q[4 * k + 1] * xv[4 * k + 1] + q[4 * k + 2] * xv[4 * k + 2] +
                     q[4 * k + 3] * xv[4 * k + 3];
            acc[r] += sc * d;
            if (first_in_group) acc[r] += __half2float(zeros[static_cast<size_t>(row) * p.groups + g]) * xs;
        }
    }
#pragma unroll
    for (int r = 0; r < R; ++r) {
        float v = acc[r];
        for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
        if (lane == 0 && row0 + r < p.out) y[row0 + r] = v;
    }
}

// Many tokens (prefill): a tiled GEMM, y[t, r] = sum_i x[t, i] * (scale[r, g] * q[r, i] + zero[r, g]) with g the
// group of column i. A block computes kGemmBM tokens by kGemmBN rows; per 32 column chunk the packed weights are
// unpacked once into shared memory as dequantized floats and the rotated x tile is staged beside them, while the
// next chunk is already loaded into registers. Each thread accumulates 4 tokens by 8 rows in column order: a partial
// sum per 32 column chunk, added to the total (short chains instead of one over all columns). A token's result does
// not depend on which other tokens share its chunk. The sum is the same dot product as ecq_qmv in a different
// association (dequantized weights instead of scale * dot + zero * sum), float32 throughout.
constexpr int kGemmBM = 64;
constexpr int kGemmBN = 128;
constexpr int kGemmBK = 32;
constexpr int kGemmThreads = 256;
constexpr int kGemmXPad = 4;  // keeps the transposed x tile stores off a single bank

template <int BITS>
__global__ void __launch_bounds__(kGemmThreads)
ecq_qgemm(const uint32_t* __restrict__ qweight, const __half* __restrict__ scales, const __half* __restrict__ zeros,
          const float* __restrict__ xr, QmvParams p, float* __restrict__ y) {
    __shared__ __align__(16) float ws[kGemmBK][kGemmBN];
    __shared__ __align__(16) float xs[kGemmBK][kGemmBM + kGemmXPad];
    const uint32_t tid = threadIdx.x;
    const uint32_t m0 = blockIdx.y * kGemmBM, n0 = blockIdx.x * kGemmBN;
    const uint32_t chunks = p.in / kGemmBK;

    // Loader roles. Weights: row n0 + (tid >> 1), columns [16 h, 16 h + 16) of the chunk with h = tid & 1.
    const uint32_t wrow = tid >> 1, wh = tid & 1;
    const bool wvalid = n0 + wrow < p.out;
    const uint32_t* wsrc = qweight + static_cast<size_t>(wvalid ? n0 + wrow : 0) * p.words_per_row;
    const __half* ssrc = scales + static_cast<size_t>(wvalid ? n0 + wrow : 0) * p.groups;
    const __half* zsrc = zeros + static_cast<size_t>(wvalid ? n0 + wrow : 0) * p.groups;
    // x: token m0 + (tid & 63), columns [4 j, 4 j + 4) for j = tid >> 6 and j + 4.
    const uint32_t xm = tid & 63, xj = tid >> 6;
    const bool xvalid = m0 + xm < p.n_tokens;
    const float* xsrc = xr + static_cast<size_t>(xvalid ? m0 + xm : 0) * p.in;

    uint32_t wa = 0, wb = 0;
    float sc = 0.f, zr = 0.f;
    float4 xa = make_float4(0.f, 0.f, 0.f, 0.f), xb = xa;
    auto fetch = [&](uint32_t c) {
        if (wvalid) {
            if constexpr (BITS == 4) {
                const uint2 w = reinterpret_cast<const uint2*>(wsrc + 4 * c)[wh];
                wa = w.x, wb = w.y;
            } else {
                // Columns 16 h + j are bits [48 h + 3 j, ...) of the chunk's three words.
                const uint32_t* w = wsrc + 3 * c;
                if (wh == 0) wa = w[0], wb = w[1];
                else wa = w[1], wb = w[2];
            }
            const uint32_t g = c / p.chunks_per_group;
            sc = __half2float(ssrc[g]);
            zr = __half2float(zsrc[g]);
        }
        if (xvalid) {
            const float4* xp = reinterpret_cast<const float4*>(xsrc + static_cast<size_t>(c) * kGemmBK);
            xa = xp[xj];
            xb = xp[xj + 4];
        }
    };
    auto stage = [&]() {
        if constexpr (BITS == 4) {
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                ws[16 * wh + j][wrow] = wvalid ? fmaf(sc, small_u2f((wa >> (4 * j)) & 0xFu), zr) : 0.f;
                ws[16 * wh + 8 + j][wrow] = wvalid ? fmaf(sc, small_u2f((wb >> (4 * j)) & 0xFu), zr) : 0.f;
            }
        } else {
            const uint64_t v = wh == 0 ? (static_cast<uint64_t>(wa) | (static_cast<uint64_t>(wb) << 32))
                                       : ((static_cast<uint64_t>(wa) >> 16) | (static_cast<uint64_t>(wb) << 16));
#pragma unroll
            for (int j = 0; j < 16; ++j)
                ws[16 * wh + j][wrow] = wvalid ? fmaf(sc, small_u2f(static_cast<uint32_t>(v >> (3 * j)) & 7u), zr) : 0.f;
        }
        const uint32_t ka = 4 * xj, kb = 4 * (xj + 4);
        xs[ka][xm] = xa.x, xs[ka + 1][xm] = xa.y, xs[ka + 2][xm] = xa.z, xs[ka + 3][xm] = xa.w;
        xs[kb][xm] = xb.x, xs[kb + 1][xm] = xb.y, xs[kb + 2][xm] = xb.z, xs[kb + 3][xm] = xb.w;
    };

    // Compute roles: tokens 4 ty .. 4 ty + 3, rows 4 tx .. 4 tx + 3 and 64 + 4 tx .. 64 + 4 tx + 3.
    const uint32_t tx = tid & 15, ty = tid >> 4;
    float acc[4][8] = {};
    fetch(0);
    for (uint32_t c = 0; c < chunks; ++c) {
        __syncthreads();
        stage();
        __syncthreads();
        if (c + 1 < chunks) fetch(c + 1);
        float part[4][8] = {};
#pragma unroll
        for (int k = 0; k < kGemmBK; ++k) {
            const float4 a = *reinterpret_cast<const float4*>(&xs[k][4 * ty]);
            const float4 b0 = *reinterpret_cast<const float4*>(&ws[k][4 * tx]);
            const float4 b1 = *reinterpret_cast<const float4*>(&ws[k][64 + 4 * tx]);
            const float av[4] = {a.x, a.y, a.z, a.w};
            const float bv[8] = {b0.x, b0.y, b0.z, b0.w, b1.x, b1.y, b1.z, b1.w};
#pragma unroll
            for (int i = 0; i < 4; ++i)
#pragma unroll
                for (int j = 0; j < 8; ++j) part[i][j] = fmaf(av[i], bv[j], part[i][j]);
        }
#pragma unroll
        for (int i = 0; i < 4; ++i)
#pragma unroll
            for (int j = 0; j < 8; ++j) acc[i][j] += part[i][j];
    }
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const uint32_t m = m0 + 4 * ty + i;
        if (m >= p.n_tokens) break;
        float* yr = y + static_cast<size_t>(m) * p.out;
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const uint32_t n = n0 + 64 * h + 4 * tx;
            if (n + 4 <= p.out && (p.out & 3) == 0) {
                *reinterpret_cast<float4*>(yr + n) =
                    make_float4(acc[i][4 * h], acc[i][4 * h + 1], acc[i][4 * h + 2], acc[i][4 * h + 3]);
            } else {
                for (int j = 0; j < 4; ++j)
                    if (n + j < p.out) yr[n + j] = acc[i][4 * h + j];
            }
        }
    }
}

template <int BITS>
void launch_qmv(const uint32_t* qw, const __half* sc, const __half* zr, const float* xr, const float* xsum,
                const QmvParams& qp, float* y, int sms, cudaStream_t stream) {
    if (qp.n_tokens >= kGemmMinTokens) {
        const dim3 grid((qp.out + kGemmBN - 1) / kGemmBN, (qp.n_tokens + kGemmBM - 1) / kGemmBM);
        ecq_qgemm<BITS><<<grid, kGemmThreads, 0, stream>>>(qw, sc, zr, xr, qp, y);
        return;
    }
    if (qp.n_tokens == 1) {
        // The most rows per warp that still leaves at least two blocks per SM.
        const uint32_t target = 2u * static_cast<uint32_t>(sms);
        auto blocks_for = [&](uint32_t r) { return (qp.out + kRowsPerBlock * r - 1) / (kRowsPerBlock * r); };
        if (blocks_for(4) >= target) {
            ecq_qmv1<BITS, 4><<<blocks_for(4), 32 * kRowsPerBlock, 0, stream>>>(qw, sc, zr, xr, xsum, qp, y);
            return;
        }
        if (blocks_for(2) >= target) {
            ecq_qmv1<BITS, 2><<<blocks_for(2), 32 * kRowsPerBlock, 0, stream>>>(qw, sc, zr, xr, xsum, qp, y);
            return;
        }
    }
    const unsigned blocks = (qp.out + kRowsPerBlock - 1) / kRowsPerBlock;
    ecq_qmv<BITS><<<blocks, 32 * kRowsPerBlock, 0, stream>>>(qw, sc, zr, xr, xsum, qp, y);
}

int sm_count() {
    static int n = 0;
    if (n == 0) {
        int dev = 0;
        if (cudaGetDevice(&dev) != cudaSuccess ||
            cudaDeviceGetAttribute(&n, cudaDevAttrMultiProcessorCount, dev) != cudaSuccess || n <= 0)
            n = 1;
    }
    return n;
}

template <typename T>
bool upload(T*& dst, const void* src, uint64_t nbytes, std::string& err, const char* what) {
    cudaError_t e = cudaMalloc(reinterpret_cast<void**>(&dst), nbytes);
    if (e != cudaSuccess) return (err = cuda_error(what, e)), false;
    e = cudaMemcpy(dst, src, nbytes, cudaMemcpyHostToDevice);
    if (e != cudaSuccess) return (err = cuda_error(what, e)), false;
    return true;
}

}  // namespace

std::string cuda_error(const char* what, cudaError_t e) {
    return std::string(what) + ": " + cudaGetErrorName(e) + " (" + cudaGetErrorString(e) + ")";
}

std::string unsupported_reason(const QLinearDesc& d) {
    if (d.block_size > kMaxBlock)
        return "block_size " + std::to_string(d.block_size) + " exceeds the kernel cap " + std::to_string(kMaxBlock);
    if (d.group_size % 32 || d.block_size % d.group_size)
        return "group_size " + std::to_string(d.group_size) + " must be a multiple of 32 dividing block_size";
    if (d.strides.size() > kMaxStages)
        return std::to_string(d.strides.size()) + " plate stages exceed the kernel cap " + std::to_string(kMaxStages);
    for (uint32_t t : d.strides)
        if (d.block_size % (2 * t))
            return "stride " + std::to_string(t) + " pairs cross a Hadamard block of " + std::to_string(d.block_size);
    return std::string();
}

QLinear::~QLinear() { release(); }

void QLinear::release() {
    for (void* p : {static_cast<void*>(d_qweight_), static_cast<void*>(d_scales_), static_cast<void*>(d_zeros_),
                    static_cast<void*>(d_signs_), static_cast<void*>(d_theta_), static_cast<void*>(d_stage_theta_),
                    static_cast<void*>(d_xr_), static_cast<void*>(d_xsum_)})
        if (p) cudaFree(p);
    d_qweight_ = nullptr;
    d_scales_ = d_zeros_ = nullptr;
    d_signs_ = nullptr;
    d_theta_ = d_stage_theta_ = d_xr_ = d_xsum_ = nullptr;
    scratch_tokens_ = 0;
    base_theta_.clear();
    stage_strides_.clear();
    base_active_ = plate_active_ = false;
}

uint64_t QLinear::weight_bytes() const {
    return desc_.qweight->nbytes + desc_.scales->nbytes + desc_.zeros->nbytes;
}

bool QLinear::load(const Model& model, const QLinearDesc& desc, std::string& err) {
    release();
    desc_ = desc;
    if (std::string why = unsupported_reason(desc); !why.empty()) return (err = desc.name + ": " + why), false;
    size_t free_b = 0, total_b = 0;
    cudaError_t e = cudaMemGetInfo(&free_b, &total_b);
    if (e != cudaSuccess) return (err = cuda_error("cudaMemGetInfo", e)), false;
    const uint64_t need = weight_bytes() + desc.signs->nbytes + (desc.theta ? desc.theta->nbytes : 0);
    const uint64_t headroom = 512ull << 20;
    if (need + headroom > free_b)
        return (err = desc.name + " needs " + std::to_string(need >> 20) + " MiB but the device has " +
                      std::to_string(free_b >> 20) + " MiB free"), false;
    if (!upload(d_qweight_, model.bytes(*desc.qweight), desc.qweight->nbytes, err, "upload qweight") ||
        !upload(d_scales_, model.bytes(*desc.scales), desc.scales->nbytes, err, "upload scales") ||
        !upload(d_zeros_, model.bytes(*desc.zeros), desc.zeros->nbytes, err, "upload zeros") ||
        !upload(d_signs_, model.bytes(*desc.signs), desc.signs->nbytes, err, "upload signs"))
        return false;
    if (desc.theta) {
        const float* th = reinterpret_cast<const float*>(model.bytes(*desc.theta));
        const uint64_t n = desc.theta->nbytes / sizeof(float);
        base_theta_.assign(th, th + n);
        base_active_ = plate_active_ = std::any_of(th, th + n, [](float v) { return v != 0.f; });
        if (!upload(d_theta_, th, desc.theta->nbytes, err, "upload theta")) return false;
    }
    return true;
}

bool QLinear::set_theta(const std::vector<float>& theta, std::string& err) {
    if (!desc_.theta) return (err = desc_.name + " has no plate to override"), false;
    const uint64_t want = desc_.strides.size() * static_cast<uint64_t>(desc_.in / 2);
    if (theta.size() != want)
        return (err = desc_.name + ": theta override has " + std::to_string(theta.size()) + " values, need " +
                      std::to_string(want)), false;
    cudaError_t e = cudaMemcpy(d_theta_, theta.data(), want * sizeof(float), cudaMemcpyHostToDevice);
    if (e != cudaSuccess) return (err = cuda_error("upload theta override", e)), false;
    base_theta_ = theta;
    base_active_ = std::any_of(theta.begin(), theta.end(), [](float v) { return v != 0.f; });
    if (stage_strides_.empty()) plate_active_ = base_active_;
    return true;
}

bool QLinear::set_stages(const std::vector<float>& theta, const std::vector<uint32_t>& stage_strides,
                         std::string& err) {
    if (!desc_.theta) return (err = desc_.name + " has no plate"), false;
    const uint64_t half = desc_.in / 2;
    if (stage_strides.empty() || stage_strides.size() > kMaxStages)
        return (err = desc_.name + ": " + std::to_string(stage_strides.size()) + " stages, need 1.." +
                      std::to_string(kMaxStages)),
               false;
    for (uint32_t t : stage_strides)
        if (t == 0 || desc_.block_size % (2 * t))
            return (err = desc_.name + ": stride " + std::to_string(t) + " does not fit the Hadamard block"), false;
    if (theta.size() != stage_strides.size() * half)
        return (err = desc_.name + ": " + std::to_string(theta.size()) + " stage angles, need " +
                      std::to_string(stage_strides.size() * half)),
               false;
    if (!d_stage_theta_) {
        const cudaError_t e = cudaMalloc(reinterpret_cast<void**>(&d_stage_theta_), sizeof(float) * kMaxStages * half);
        if (e != cudaSuccess) return (err = cuda_error("alloc stage angles", e)), false;
    }
    const cudaError_t e = cudaMemcpy(d_stage_theta_, theta.data(), theta.size() * sizeof(float), cudaMemcpyHostToDevice);
    if (e != cudaSuccess) return (err = cuda_error("upload stage angles", e)), false;
    stage_strides_ = stage_strides;
    plate_active_ = std::any_of(theta.begin(), theta.end(), [](float v) { return v != 0.f; });
    return true;
}

void QLinear::clear_stages() {
    stage_strides_.clear();
    plate_active_ = base_active_;
}

uint32_t QLinear::stage_count() const {
    return static_cast<uint32_t>(stage_strides_.empty() ? desc_.strides.size() : stage_strides_.size());
}

bool QLinear::ensure_scratch(uint32_t n_tokens, std::string& err) {
    if (n_tokens <= scratch_tokens_) return true;
    if (d_xr_) cudaFree(d_xr_);
    if (d_xsum_) cudaFree(d_xsum_);
    d_xr_ = d_xsum_ = nullptr;
    scratch_tokens_ = 0;
    cudaError_t e = cudaMalloc(reinterpret_cast<void**>(&d_xr_), sizeof(float) * n_tokens * desc_.in);
    if (e != cudaSuccess) return (err = cuda_error("alloc xr", e)), false;
    e = cudaMalloc(reinterpret_cast<void**>(&d_xsum_), sizeof(float) * n_tokens * (desc_.in / desc_.group_size));
    if (e != cudaSuccess) return (err = cuda_error("alloc xsum", e)), false;
    scratch_tokens_ = n_tokens;
    return true;
}

bool QLinear::forward(const float* d_x, uint32_t n_tokens, float* d_y, cudaStream_t stream, std::string& err) {
    if (n_tokens == 0) return (err = "n_tokens is 0"), false;
    if (!ensure_scratch(n_tokens, err)) return false;
    return forward(d_x, n_tokens, d_y, d_xr_, d_xsum_, stream, err);
}

bool QLinear::forward(const float* d_x, uint32_t n_tokens, float* d_y, float* d_xr, float* d_xsum, cudaStream_t stream,
                      std::string& err) {
    if (n_tokens == 0) return (err = "n_tokens is 0"), false;
    if (n_tokens > 65535) return (err = "n_tokens exceeds the rotate grid limit 65535"), false;
    const QLinearDesc& d = desc_;

    RotParams rp{};
    rp.in = d.in;
    rp.block = d.block_size;
    rp.group = d.group_size;
    const bool staged = !stage_strides_.empty();
    const std::vector<uint32_t>& strides = staged ? stage_strides_ : d.strides;
    rp.nstages = static_cast<uint32_t>(strides.size());
    for (size_t s = 0; s < strides.size(); ++s) rp.strides[s] = strides[s];
    rp.inv_sqrt_block = 1.0f / std::sqrt(static_cast<float>(d.block_size));
    rp.plate = plate_active_ ? 1 : 0;
    const dim3 rgrid(d.in / d.block_size, n_tokens);
    // At least one full warp so the group sums always have a worker; idle lanes skip the loops.
    const int rthreads = static_cast<int>(std::min<uint32_t>(kRotateThreads, std::max<uint32_t>(32, d.block_size / 2)));
    ecq_rotate<<<rgrid, rthreads, d.block_size * sizeof(float), stream>>>(
        d_x, d_signs_, staged ? d_stage_theta_ : d_theta_, rp, d_xr, d_xsum);

    QmvParams qp{};
    qp.out = d.out;
    qp.in = d.in;
    qp.words_per_row = d.words_per_row();
    qp.groups = d.in / d.group_size;
    qp.chunks_per_group = d.group_size / 32;
    qp.n_tokens = n_tokens;
    const auto* sc = reinterpret_cast<const __half*>(d_scales_);
    const auto* zr = reinterpret_cast<const __half*>(d_zeros_);
    if (d.bits == 4)
        launch_qmv<4>(d_qweight_, sc, zr, d_xr, d_xsum, qp, d_y, sm_count(), stream);
    else
        launch_qmv<3>(d_qweight_, sc, zr, d_xr, d_xsum, qp, d_y, sm_count(), stream);
    cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) return (err = cuda_error("qlinear launch", e)), false;
    return true;
}

}  // namespace ecq::cuda
