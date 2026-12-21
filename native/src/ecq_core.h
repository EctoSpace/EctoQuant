// EctoQuant native core: zero-copy model mapping, Metal context, and the fused qlinear op.
#pragma once

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace ecq {

struct Tensor {
    std::string dtype;
    std::vector<int64_t> shape;
    uint64_t offset = 0;
    uint64_t nbytes = 0;
};

struct BufRef {
    id<MTLBuffer> buf = nil;
    NSUInteger off = 0;
};

// A model file (.ecqf or .hsos3) mapped read-only and wrapped by no-copy Metal buffers.
class Model {
public:
    ~Model();
    bool open(const std::string& path, id<MTLDevice> dev, std::string& err);
    const Tensor& tensor(const std::string& name) const;
    bool has_tensor(const std::string& name) const { return tensors_.count(name) != 0; }
    BufRef bind(const std::string& name) const;
    const uint8_t* host(const std::string& name) const;
    NSDictionary* manifest() const { return manifest_; }
    NSDictionary* module(const std::string& name) const;
    std::string kind;            // "ecqf" or "hsos3"
    std::string fingerprint_hex; // canonical tensor table SHA-256 from the header
    uint64_t file_size = 0;
    size_t window_count() const { return windows_.size(); }
    const std::vector<id<MTLBuffer>>& windows() const { return windows_; }
    // Bytes of the mapped model file currently resident in physical memory (mincore over the mapping).
    uint64_t resident_bytes() const;

private:
    int fd_ = -1;
    uint8_t* base_ = nullptr;
    size_t map_len_ = 0;
    uint64_t window_step_ = 0;
    std::vector<id<MTLBuffer>> windows_;
    std::unordered_map<std::string, Tensor> tensors_;
    NSDictionary* manifest_ = nil;
};

// Metal device, queue, and compiled pipelines.
class Gpu {
public:
    bool init(const std::string& metallib_path, std::string& err);
    id<MTLComputePipelineState> pipe(const std::string& fn);
    id<MTLDevice> dev = nil;
    id<MTLCommandQueue> queue = nil;
    id<MTLLibrary> lib = nil;

private:
    std::unordered_map<std::string, id<MTLComputePipelineState>> pipes_;
};

// One qlinear module resolved against a Model.
struct QLinear {
    std::string name;
    uint32_t out = 0, in = 0, bits = 0, group = 0, block = 0, seed = 0;
    std::vector<uint32_t> strides;
    bool has_plate = false;      // phase_theta tensor exists
    bool plate_active = false;   // some angle is nonzero (base or cartridge)
    bool base_active = false;    // some base angle is nonzero (plate_active without cartridges)
    BufRef qweight, scales, zeros, signs, theta;
    id<MTLBuffer> theta_override = nil;  // cartridge-applied theta (base + delta), owned
    // Stage strides of theta_override when cartridges are stacked (empty: the module's own strides).
    std::vector<uint32_t> override_strides;
};

constexpr size_t kMaxRotStages = 16;  // stages one rotation pass can run (RotParams.strides in kernels.metal)

bool resolve_qlinear(const Model& m, Gpu& g, const std::string& name, QLinear& q, std::string& err);

// Scratch for one qlinear call: rotated input and per-group sums, sized for max_tokens x max_in.
struct QScratch {
    id<MTLBuffer> xr = nil;
    id<MTLBuffer> xsum = nil;
    id<MTLBuffer> part = nil;  // split-K partial sums of the fast prefill GEMM
    void ensure(id<MTLDevice> dev, size_t tokens, size_t in_dim);
};

// Encode y = qlinear(x) for n_tokens rows. x: [n_tokens, in], y: [n_tokens, out] (float32).
// If accumulate is true, y += result.
// verify_rows (1 <= n_tokens <= 4): use the multi-row decode matvec, whose every row is bit-identical to a one-token
// decode step (speculative verification); throws if the decode matvec is configured with 1 row per simdgroup.
void encode_qlinear(Gpu& g, id<MTLComputeCommandEncoder> enc, const QLinear& q, QScratch& s,
                    id<MTLBuffer> x, NSUInteger x_off, id<MTLBuffer> y, NSUInteger y_off,
                    uint32_t n_tokens, bool accumulate, bool fast_prefill = false, bool verify_rows = false);

std::string default_metallib_path();
double now_seconds();
size_t peak_rss_bytes();

}  // namespace ecq
