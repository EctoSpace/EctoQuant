# Milestone 2: Single-layer Metal math proof

Date: 2026-12-01 (numbers refreshed after the M3 kernel work, clean rebuild). Machine: Apple M4 Pro, 48 GB unified memory, macOS 27.2.

## Result

**PASS.** On 17 cases the worst max abs error of the native Metal qlinear is **4.34e-5** against an independent float64 recomputation, and **1.91e-5** against the official HS-OS v3 numpy reference (`np_qlinear`, float32). The threshold is 1e-4. The float32 reference itself differs from float64 by up to 3.96e-5 on these cases.

Reproduce: `make -C native && python3 -B python/tests/m2_compare.py` (full numbers in `reports/m2_compare.json`).

## What runs on the GPU

`native/src/kernels.metal`, driven by `native/src/ecq_core.mm`:

1. **Zero-copy weights.** `model.ecqf` is `mmap`ed `PROT_READ`, with its length rounded up to the 16 KiB page. It is wrapped once with `newBufferWithBytesNoCopy:length:options:MTLResourceStorageModeShared deallocator:nil`. `maxBufferLength` on this machine is 28.08 GiB, so the whole 13.12 GiB file is one buffer; the loader also implements overlapping page-aligned windows for devices with a smaller limit. Tensors are bound with `setBuffer:offset:` at their manifest offsets. The harness process peaks at 19.4 MiB RSS, because the weights are file-backed pages read in place, not copies.
2. **`ecq_rotate`** (one threadgroup per 1024-element block):
   - Rademacher sign flip from the stored bitmask.
   - In-place Sylvester FWHT in threadgroup memory, scaled by 1/sqrt(B).
   - Butterfly plate stages `(64, 1)` with `precise::cos/sin`.
   - Per-128-group sums of the rotated input.
3. **Single-token fused unpack + dequant + matvec: `ecq_qmv4r2` / `ecq_qmv3r2`.** Two output rows per simdgroup, so each x chunk is loaded once for two weight streams. Loads are coalesced `uint4` (4-bit) or word triples (3-bit, including the j = 10 and j = 21 straddles). The asymmetric zero point is applied once per group as `zero * sum(x_group)`.
4. **Multi-token: `ecq_qgemm4` / `ecq_qgemm3`.** One threadgroup per 32-row x 32-token tile. Weights are dequantized once per 32-column k-step into threadgroup memory as `q * scale + zero`, then accumulated with `simdgroup_matrix` 8x8 multiply-accumulate in float32.

## Cases (random N(0,1) inputs, real weights from `models/qwen3.8-27b.ecqf`)

| module | bits | out x in | tokens | theta | max abs vs f32 ref | max abs vs f64 | max abs y |
|---|---|---|---|---|---|---|---|
| layers.0.linear_attn.in_proj_qkv | 4 | 10240x5120 | 1 | 0 | 4.29e-06 | 3.22e-06 | 5.41 |
| layers.0.linear_attn.out_proj | 4 | 5120x6144 | 1 | 0 | 5.72e-06 | 4.97e-06 | 14.10 |
| layers.0.mlp.gate_proj | 4 | 17408x5120 | 1 | 0 | 2.15e-06 | 9.51e-07 | 3.33 |
| layers.0.mlp.down_proj | 4 | 5120x17408 | 1 | 0 | 6.14e-06 | 1.87e-06 | 5.46 |
| layers.1.linear_attn.in_proj_qkv | 3 | 10240x5120 | 1 | 0 | 5.36e-06 | 2.10e-06 | 4.81 |
| layers.1.linear_attn.out_proj | 3 | 5120x6144 | 1 | 0 | 3.34e-06 | 5.99e-06 | 5.19 |
| layers.3.self_attn.q_proj | 3 | 12288x5120 | 1 | 0 | 4.05e-06 | 2.18e-06 | 6.01 |
| layers.3.self_attn.k_proj | 3 | 1024x5120 | 1 | 0 | 2.98e-06 | 2.02e-06 | 3.88 |
| layers.3.self_attn.v_proj | 4 | 1024x5120 | 1 | 0 | 3.58e-06 | 2.17e-06 | 4.53 |
| layers.3.self_attn.o_proj | 3 | 5120x6144 | 1 | 0 | 1.53e-05 | 1.57e-05 | 52.03 |
| layers.63.mlp.down_proj (GEMM) | 4 | 5120x17408 | 4 | 0 | 1.43e-05 | 4.34e-05 | 16.98 |
| layers.3.self_attn.q_proj (GEMM) | 3 | 12288x5120 | 4 | 0 | 8.11e-06 | 1.35e-05 | 7.45 |
| layers.31.mlp.up_proj | 4 | 17408x5120 | 1 | random | 2.24e-06 | 1.02e-06 | 3.78 |
| layers.31.mlp.down_proj | 4 | 5120x17408 | 1 | random | 5.25e-06 | 3.96e-06 | 6.56 |
| layers.3.self_attn.o_proj | 3 | 5120x6144 | 1 | random | 1.91e-05 | 2.21e-05 | 19.09 |
| layers.5.linear_attn.in_proj_z (GEMM) | 3 | 6144x5120 | 2 | random | 6.91e-06 | 1.23e-05 | 4.70 |
| lm_head (all 248,320 rows) | 4 | 248320x5120 | 1 | 0 | 4.59e-06 | 2.72e-06 | 5.39 |

Nonzero theta: the shipped checkpoint has theta = 0 everywhere, and the HS-OS v3 numpy reader refuses nonzero theta. For these cases the reference applies the upstream torch `apply_givens_butterfly` (`HSOS3/src/hsos_v2/butterfly_layer.py`) to the numpy rotation. A direct numpy transcription of spec section 6 agrees with torch to within 2.1e-7.

## Single-token kernel throughput (GPU time, warm, 20 iterations)

| module | GB/s of weight + scale/zero bytes |
|---|---|
| lm_head 4-bit 248320x5120 | 257.9 |
| mlp.up_proj / down_proj 4-bit | 217 to 229 |
| 3-bit 10240x5120 / 12288x5120 | 159 to 165 |
| 3-bit 5120x6144 | 143 to 149 |
| small 1024-row projections | 73 to 93 (launch-latency bound) |

The first case of each run (65 to 80 GB/s) includes cold page faults. Prefill GEMM: 32 tokens of a 17408x5120 4-bit projection take 1.26 ms (about 4.5 TFLOPS float32).
