// Gate 1 of CUDA Phase 1: proves the toolchain emits native sm_120 code that runs on the local GPU.
// Exit 0 only when the device answers, the kernel was built for the device's own compute capability (not JIT
// compiled from older PTX), and every output element is exact.

#include <cuda_runtime.h>

#include <cstdio>
#include <vector>

__global__ void saxpy(int n, float a, const float* x, float* y) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) y[i] = a * x[i] + y[i];
}

static int fail(const char* what, cudaError_t e) {
    std::printf("%s: %s\n", what, cudaGetErrorString(e));
    return 1;
}

int main() {
    cudaDeviceProp p{};
    cudaError_t e = cudaGetDeviceProperties(&p, 0);
    if (e != cudaSuccess) return fail("cudaGetDeviceProperties", e);
    std::printf("device %s cc %d.%d\n", p.name, p.major, p.minor);

    const int n = 1 << 20;
    std::vector<float> hx(n), hy(n, 1.0f);
    for (int i = 0; i < n; ++i) hx[i] = static_cast<float>(i);
    float *x = nullptr, *y = nullptr;
    if ((e = cudaMalloc(&x, n * sizeof(float))) != cudaSuccess) return fail("cudaMalloc x", e);
    if ((e = cudaMalloc(&y, n * sizeof(float))) != cudaSuccess) return fail("cudaMalloc y", e);
    cudaMemcpy(x, hx.data(), n * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(y, hy.data(), n * sizeof(float), cudaMemcpyHostToDevice);
    saxpy<<<(n + 255) / 256, 256>>>(n, 2.0f, x, y);
    if ((e = cudaDeviceSynchronize()) != cudaSuccess) return fail("saxpy", e);
    cudaMemcpy(hy.data(), y, n * sizeof(float), cudaMemcpyDeviceToHost);
    cudaFree(x);
    cudaFree(y);

    int bad = 0;
    for (int i = 0; i < n; ++i)
        if (hy[i] != 2.0f * static_cast<float>(i) + 1.0f) ++bad;
    cudaFuncAttributes fa{};
    if ((e = cudaFuncGetAttributes(&fa, saxpy)) != cudaSuccess) return fail("cudaFuncGetAttributes", e);
    std::printf("kernel binaryVersion %d ptxVersion %d mismatches %d\n", fa.binaryVersion, fa.ptxVersion, bad);
    // binaryVersion alone cannot tell a native cubin from PTX the driver JIT-compiled for this device (both report
    // the device's version); ptxVersion names the virtual architecture the code was built from, so require both.
    const int cc = p.major * 10 + p.minor;
    const bool native = fa.binaryVersion == cc && fa.ptxVersion == cc;
    if (!native) std::printf("kernel was not built for compute capability %d (JIT fallback or wrong target)\n", cc);
    return (bad == 0 && native) ? 0 : 1;
}
