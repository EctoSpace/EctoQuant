#!/usr/bin/env bash
# Build the EctoQuant CUDA runner (libectoquant.so + ecq_cuda) on Linux (experimental, UNTESTED; measured on Windows RTX 5080).
# Auto-detects the installed GPU's compute capability via nvidia-smi unless ECQ_CUDA_ARCH is set.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

ECQ_CUDA_ARCH="${ECQ_CUDA_ARCH:-${ECTOQUANT_CUDA_ARCHS:-}}"
if [[ -z "${ECQ_CUDA_ARCH:-}" ]]; then
  CC_RAW="$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader 2>/dev/null | head -n 1 | tr -d '.[:space:]' || true)"
  if [[ -n "$CC_RAW" ]]; then
    ECQ_CUDA_ARCH="${CC_RAW}-real"
  else
    ECQ_CUDA_ARCH="89-real"
  fi
fi

echo "[ectoquant] configuring native/cuda for CMAKE_CUDA_ARCHITECTURES=${ECQ_CUDA_ARCH}"
cmake -S "$HERE" -B "$HERE/build" -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES="$ECQ_CUDA_ARCH"
cmake --build "$HERE/build" -j"$(nproc 2>/dev/null || echo 4)"
echo "[ectoquant] built $HERE/build/libectoquant.so and $HERE/build/ecq_cuda"
