// CUDA forward of one EctoQuant qlinear module (spec/FORMAT_SPEC.md section 5): y = x @ W^T with
// x3 = Bp(theta)(blockwise((x * s) @ H_B)) and W = q * scale + zero per group, computed as
// y = sum_g scale_g * dot(q_g, x3_g) + zero_g * sum(x3_g), mirroring the Metal kernels in native/src/kernels.metal.
#pragma once

#include <cuda_runtime.h>

#include <cstdint>
#include <string>
#include <vector>

#include "ecqf.h"

namespace ecq::cuda {

// Kernel limits. Model::open accepts any power-of-two block; these are what the CUDA kernels implement, checked per
// module by supported() before anything is uploaded, so a file outside them fails with a message instead of
// computing garbage.
constexpr uint32_t kMaxBlock = 4096;   // Hadamard block held in shared memory (16 KiB of f32)
constexpr uint32_t kMaxStages = 16;    // Butterfly stages per rotation: a plate, or a stack of cartridges
constexpr uint32_t kTokenTile = 4;     // tokens accumulated per pass of the matvec
constexpr uint32_t kGemmMinTokens = 8; // from this many tokens forward() runs the tiled GEMM instead

// Empty string when the CUDA kernels can run this module, else the reason they cannot.
std::string unsupported_reason(const QLinearDesc& d);

class QLinear {
public:
    QLinear() = default;
    ~QLinear();
    QLinear(const QLinear&) = delete;
    QLinear& operator=(const QLinear&) = delete;

    // Uploads qweight, scales, zeros, the sign mask and the file's plate angles to the device. The weights are never
    // written after this; cartridges change only which angles and stages the rotation runs (set_stages).
    bool load(const Model& model, const QLinearDesc& desc, std::string& err);
    // Verification only: replaces the base plate angles with host f32 [S, in/2] (the qlinear harness uses it to run
    // a random plate, and a nonzero base for the stacking check). Refused for a module without a plate.
    bool set_theta(const std::vector<float>& theta, std::string& err);
    // Runs the rotation with these stages instead of the base plate: theta [stage_strides.size(), in/2], one stride
    // per stage, at most kMaxStages. The buffer is allocated once at kMaxStages stages and reused, so a swap is one
    // copy. clear_stages() returns to the base plate. Refused for a module without a plate.
    bool set_stages(const std::vector<float>& theta, const std::vector<uint32_t>& stage_strides, std::string& err);
    void clear_stages();
    bool has_plate() const { return desc_.theta != nullptr; }
    // The base angles [S, in/2] on the host (empty without a plate).
    const std::vector<float>& base_theta() const { return base_theta_; }
    uint32_t stage_count() const;
    // y [n_tokens, out] = qlinear(x [n_tokens, in]); x and y are device pointers.
    bool forward(const float* d_x, uint32_t n_tokens, float* d_y, cudaStream_t stream, std::string& err);
    // The same with caller scratch, so many modules share one workspace and nothing is allocated per call:
    // d_xr holds n_tokens * in floats and d_xsum n_tokens * (in / group_size) floats.
    bool forward(const float* d_x, uint32_t n_tokens, float* d_y, float* d_xr, float* d_xsum, cudaStream_t stream,
                 std::string& err);

    const QLinearDesc& desc() const { return desc_; }
    bool plate_active() const { return plate_active_; }
    // Bytes the matvec streams per call: qweight + scales + zeros.
    uint64_t weight_bytes() const;

private:
    bool ensure_scratch(uint32_t n_tokens, std::string& err);
    void release();

    QLinearDesc desc_;
    uint32_t* d_qweight_ = nullptr;
    uint16_t* d_scales_ = nullptr;
    uint16_t* d_zeros_ = nullptr;
    uint8_t* d_signs_ = nullptr;
    float* d_theta_ = nullptr;        // base plate angles
    float* d_stage_theta_ = nullptr;  // [kMaxStages, in/2] stacked angles, allocated on first set_stages
    float* d_xr_ = nullptr;
    float* d_xsum_ = nullptr;
    uint32_t scratch_tokens_ = 0;
    std::vector<float> base_theta_;
    std::vector<uint32_t> stage_strides_;  // non-empty while stages replace the base plate
    bool base_active_ = false;
    bool plate_active_ = false;
};

// Formats a CUDA error with the call that produced it.
std::string cuda_error(const char* what, cudaError_t e);

}  // namespace ecq::cuda
