# CUDA phase 1: sm_120 toolchain, geometry from the file, one qlinear layer

Machine: RTX 5080 16 GB (compute capability 12.0), Windows 11, MSVC 19.44, CMake 4.2, Ninja 1.13, nvcc 13.0.88
(pinned by `native/cuda/build.bat`; the default `CUDA_PATH` is 12.6, which cannot target sm_120).
Build: `cmd /c "native\cuda\build.bat"` from the repo root, output in `native\cuda\build\` (ignored by git).

Scope is the three checks planned for phase 1 of the CUDA bring-up. The rest of that phase is listed as not done
at the end.

## Gate 1: nvcc compiles and runs an sm_120 kernel: PASS

`native/cuda/build/smoke_sm120.exe` runs saxpy over 1,048,576 floats and checks every element exactly. It also
reads the kernel's attributes and fails unless both the binary and PTX version equal the device's compute capability,
so a driver JIT fallback cannot pass.

| check | result |
|---|---|
| smoke run | `device NVIDIA GeForce RTX 5080 cc 12.0`, `binaryVersion 120 ptxVersion 120 mismatches 0`, exit 0 |
| `cuobjdump` on `smoke_sm120.exe` and `ecq_cuda.exe` | only `sm_120` cubins, no PTX |
| negative control: same kernel built for `compute_75` PTX only | runs through the JIT, smoke reports `ptxVersion 75` and exits 1 |

The negative control caught a real bug on the way: CMake's `project()` sets `CMAKE_CUDA_ARCHITECTURES=75` by default
before a later `if(NOT DEFINED)` can apply, so the first build was sm_75 and the old smoke check passed through the
JIT. `CMakeLists.txt` now sets `120-real` in the cache before `project()`.

## Gate 2: geometry read from the .ecqf file, no model sizes in the code: PASS

`native/cuda/src/ecqf.cpp` maps the file and checks it before use: magic, version, alignment, every offset and the
file size, the manifest SHA-256 and the canonical tensor table SHA-256 (same canonical JSON as `python/ecqformat.py`),
and every tensor's alignment, byte size, bounds and overlap. Layer count, hidden, intermediate, heads, KV heads,
head dim, vocab and layer types come from the manifest `text_config`; each qlinear's out, in, bits, group, block,
seed and stage strides come from `modules`, and each is checked against the shapes and dtypes of its five tensors.
The only numbers in the CUDA sources are format constants (32 columns per 4 or 3 packed words, warp size) and the
kernel limits that `unsupported_reason` reports.

`ecq_cuda info` on two files, with the same binary:

Since 2026-12-19 the published 9B is a newer build (fingerprint `48082950...`, attention requantized with GPTQ, same bit widths and kernels); the measurements here are of the first build and are kept as records.

| | Qwen3.5 9B (`models/qwen3.5-9b/qwen3.5-9b.ecqf`) | synthetic 27B geometry (`python/tests/make_synth_ecqf.py`) |
|---|---|---|
| fingerprint | `52881694b1b79e39...` (matches Python; the file before the v0.1.0 re-wrap, now `f566de227a652c84...` with the same tensor bytes) | `df63767a79f22ace...` |
| tensors | 1,038 | 36 |
| layers | 32 (24 linear, 8 full attention) | 4 (3 linear, 1 full attention) |
| hidden / intermediate / vocab | 4,096 / 12,288 / 248,320 | 5,120 / 17,408 / 2,048 |
| qlinear inputs | 4,096 and 12,288 | 5,120, 6,144 and 17,408 (the real 27B input widths) |
| qlinear bits | 87 at 3 bit, 114 at 4 bit | 4 at 3 bit, 4 at 4 bit |
| block / group / strides | 1,024 / 128 / [64,1] (lm_head: none) | same |
| modules CUDA cannot run | 0 | 0 |

Corrupting one byte of a copy of the synthetic file in the manifest, the tensor table digest, the header file size
or the magic makes `ecq_cuda info` refuse it with the matching message and exit 1.

## Gate 3: one quantized Butterfly linear layer matches PyTorch: PASS

Kernels (`native/cuda/src/qlinear.cu`):
- `ecq_rotate` applies the sign mask, the blockwise Hadamard transform and the Butterfly plate stages in shared
  memory, and writes per-group sums of the rotated input.
- `ecq_qmv<3>` and `ecq_qmv<4>` compute the dequantized matrix-vector product, one warp per output row and up to four
  tokens per pass: `y = sum over groups of scale * dot(q, x) + zero * xsum`.

Test: `python/tests/cuda_qlinear_compare.py` picks cases from the manifest and runs them in `ecq_cuda qlinear`. It
compares each output with two references:
- **spec f64**: PyTorch float64, written from `spec/FORMAT_SPEC.md` sections 5 and 6, which unpacks the bitstream
  independently of the kernel.
- **official f32**: the upstream HS-OS v3 reader and `apply_givens_butterfly`, loaded read-only through
  `--hsos-src`.

The tolerance, max absolute error below 1e-4, was fixed before the first CUDA run.

The plates stored in the 9B file are all zero, so every module also runs with a random override plate (theta
uniform in plus or minus pi). That exercises all Givens stages. The synthetic file stores nonzero plates (theta in
plus or minus 0.3) on its layer 3 modules, so its four file plate cases test the plate read from the file, with the
plate path active. The "plate effect" column is how far that output
moves from the no-plate output, which shows the plate path is live and not skipped.

| file | cases | worst vs spec f64 | worst vs official f32 | smallest plate effect | result |
|---|---|---|---|---|---|
| 9B | 24 | 5.92e-06 | 8.58e-06 | 3.67 | PASS |
| synthetic 27B geometry | 12 | 7.22e-06 | 1.34e-05 | 9.50 | PASS |

Cases cover:
- every qlinear of the first full attention layer, with the file plate and with a random plate;
- every qlinear of the first linear attention layer, with a random plate;
- a 3 bit module at 5 tokens;
- the widest input module at 3 and 5 tokens, which exercises the multi-token path;
- `lm_head`, which has no plate.

Per case numbers are in `reports/cuda_phase1_9b.json` and `reports/cuda_phase1_synth27b.json`.

Timing of this first port (CUDA events, 50 calls after 3 warmups, one token unless stated). It is correctness work
and not tuned yet:

| module (9B) | shape | ms per call | weight GB/s |
|---|---|---|---|
| lm_head, 4 bit | 248320 x 4096 | 1.281 | 422 |
| mlp.up_proj, 4 bit, random plate | 12288 x 4096 | 0.072 | 370 |
| mlp.down_proj, 4 bit, random plate | 4096 x 12288 | 0.086 | 310 |
| self_attn.q_proj, 3 bit, random plate | 8192 x 4096 | 0.106 | 128 |
| self_attn.k_proj, 3 bit | 1024 x 4096 | 0.026 | 66 |

Small matrices are dominated by launch time; this is what the per token CUDA Graph in phase 2 is for. The 3 bit path
reaches about a third of the 4 bit bandwidth, so it is the first kernel to tune.

## Not done from phase 1 of the plan

- `ecq_cuda.dll` and `libectoquant_cuda.so` exporting `ectoquant.h`; the code is a static library plus a test harness
  today.
- CUDA Graph capture and replay.
- Butterfly plate backward kernel and the comparison with `plate.py`.
- WSL2 build and run.
- Geometry not seen in either file is untested:
  - an `out` that is not a multiple of the 8 rows per block;
  - block sizes other than 1024 and group sizes other than 128;
  - stage counts other than 0 and 2.

  The kernels accept these, but they have no test yet.
- The real Qwen3.8-27B `.ecqf` is not on this machine. Only its geometry (input widths, block, group, strides, both
  bit widths) is tested, through the synthetic file.
