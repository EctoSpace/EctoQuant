# native/ (ectoquant)

Native macOS Apple Silicon runner: Metal kernels (`src/kernels.metal`), an Objective-C++ engine with a plain C ABI (`src/ectoquant.h`, built as `build/libectoquant.dylib`), a C CLI (`build/ectoquant`), and the M2 harness (`build/ecq_m2`).

Build: `make -C native`. See `reports/m2_report.md` and `reports/m3_report.md` for verification and benchmarks, and `spec/FORMAT_SPEC.md` section 7 for the zero-copy mmap loading contract.

**Sidecars.** `ecq_open` (and every CLI command) checks the tokenizer folder against the SHA-256 hashes the `.ecqf` pins in `provenance.sidecar_sha256` and refuses to open on a mismatch. `tokenizer.json` and `chat_template.jinja` are required (the chat template is implemented in code, so its hash proves the code matches it). The verified copies for Qwen3.8-27B live in `sidecars/qwen3.8-27b/`; pass `--tokenizer-dir sidecars/qwen3.8-27b`. Without the flag the model file's own directory is used.

**Prefill paths.**
- Default (exact): float32 `simdgroup_matrix` GEMM (`ecq_qgemm4` / `ecq_qgemm3`). This is the path verified against the reference runner (`python/tests/m3_compare.py`).
- `--fast-prefill` (CLI) or `ecq_set_fast_prefill(handle, 1)` (C ABI) is opt-in. Prompt chunks then use `ecq_qgemm{4,3}_f{32,48,64}`: weights are dequantized to half, activations are staged as half, and accumulation is float32. Token tiles are sized to the chunk, with deterministic split-K for narrow outputs. The Gated DeltaNet recurrence uses `ecq_deltanet_fast`, which keeps the state in registers. Logits are close to the exact path but not bit-identical; `m3_compare.py` gates it separately. Decode (one token per step) uses the same kernels on both paths; it differs only through the prefill state it starts from.

**Weights residency.** At open, the weight windows go into an `MTLResidencySet` attached to the queue. The GPU mapping is then built during load instead of inside the first timed forward pass. Set `ECQ_NO_RESIDENCY=1` to compare without it.

**Diagnostics.** `ECQ_PROFILE=1` splits every forward pass into one command buffer per section and prints the GPU time per section for the prefill. It is slow, so use it only for diagnosis.

**Speed mode (`--mtp HEAD`, C ABI `ecq_load_mtp`).** Opt-in speculative decoding with the checkpoint's own multi-token-prediction head, stored as a sidecar `.ecqf` (`experiments/mtp/build_mtp_head.py`, 215 MiB) whose manifest names the main file's fingerprint; a head for another file is refused. Each step the head drafts one token, the main model scores [next token, draft] with `ecq_qmv{4,3}r{R}t2` (each weight chunk read once for both rows), and a rejected draft is rolled back from snapshots of the DeltaNet recurrent and convolution states (`ecq_copy4`). The verify kernels perform, for every row, the same float operations as the one-token decode kernels `ecq_qmv{4,3}r2`, and the DeltaNet/conv steps run row by row with the decode kernels, so every emitted token and its logits are bitwise identical to plain decoding (checked on 24 prompts, `experiments/mtp/results/spec_bench_*.json`). Rows per simdgroup for verify: 3-bit 2, 4-bit 4 (`ECQ_VERIFY_ROWS3`, `ECQ_VERIFY_ROWS4`). Diagnostics: `ECQ_BENCH_QMV=1` (matvec time by bit width, 1 vs 2 rows) and `ECQ_BENCH_VERIFY=N` (decode step vs verify step; timing only, use `--max-tokens 1`).
