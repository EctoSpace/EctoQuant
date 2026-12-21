# Milestone 3: Full native runner and M4 Pro benchmark

Date: 2026-12-01 (updated with PPL, sidecars, `--fast-prefill` and residency). Machine: Apple M4 Pro (20-core GPU, verified with `system_profiler`), 48 GB unified memory, macOS 27.2.1.

## Architecture

The forward pass, the KV cache, the DeltaNet state and the tokenizer are **Objective-C++ + Metal**. They live in `native/src/`, are built as `libectoquant.dylib`, and expose a plain C ABI.

## Result: speed, memory and quality side by side

Speed and memory come from `benchmarks/run_benchmark.py`, with full results in `reports/m3_bench/results.json`. Every run is greedy, uses the same chat prompt (42 prompt tokens, 256 new tokens), and is warm. Each runner got one unmeasured warm-up and then 3 measured repeats, with the order rotated so no runner always went first. The MLX reference was run once.

Quality is WikiText-2 perplexity from `benchmarks/wikitext_ppl.py` (`reports/ppl_wikitext2.json`), measured on upstream's exact "v2 slice" (definition below).

| runner | weights on disk | first token, s (min / median / max) | decode tok/s (min / median / max) | memory used | WikiText-2 PPL (v2 slice) |
|---|---|---|---|---|---|
| **EctoQuant native, exact prefill (default)** | 13.12 GiB | 0.776 / 0.800 / 0.812 | **13.39 / 13.41 / 13.50** | **14.16 GiB (15.2 GB)** | 8.0154 |
| **EctoQuant native, `--fast-prefill`** | 13.12 GiB | **0.529 / 0.529 / 0.558** | 13.38 / 13.41 / 13.43 | 14.17 GiB (15.2 GB) | 8.0157 |
| llama.cpp b12359 Metal, `Qwen3.8-27B-UD-Q4_K_XL.gguf` | 16.45 GiB | 0.578 / 0.587 / 0.591 | 12.08 / 12.12 / 12.17 | 15.95 GiB (17.1 GB) | **7.6250** |
| EctoQuant reference (MLX, `python/reference_runner.py`) | 13.12 GiB | 0.924 | 10.15 | 25.07 GiB | 8.0154 |

For context, upstream measured on the same slice (bf16 activations, CUDA): HS-OS v3 at **8.0249** (`HSOS3/logs/v3_bench2.log`) and dense BF16 at **7.5686** (`HSOS3/logs/v3_validate_stream.log`).

`llama-bench` on the baseline: pp42 72.3 tok/s, tg128 11.9 tok/s.

**Reading the table.**
- **Speed.** Native decode is about 10.6 percent faster than the baseline, median against median, and every native run beat every llama.cpp run.
  - With `--fast-prefill`, the first token arrives in 0.529 s against 0.587 s, about 10 percent faster, and the slowest fast run (0.558 s) still beat the fastest llama.cpp run (0.578 s).
  - The exact default path takes 0.800 s.
- **Memory.** Native uses about 1.8 GiB less.
- **Quality.** The GGUF is better: PPL 7.625 against 8.015, so it sits about 0.06 above dense BF16 while the EctoQuant checkpoint sits about 0.45 above. The GGUF also stores 3.3 GiB more weights.
  - The sample is upstream's slice, only 1022 predicted tokens. Both models score the same tokens and the gap is 5 percent, so the direction is very likely real, but the exact size is a small-sample estimate.
- **Overall.** EctoQuant wins on size, memory and speed on this Mac, and loses on quality at this bit budget.

**Output identity.**
- Native output is identical across the three repeats.
- The `--fast-prefill` output is identical to the exact path for all 256 tokens.
- The exact path is identical to the MLX reference for all 256 tokens.

### The PPL slice and why the numbers are comparable

The slice is transcribed from upstream's code: `load_official_wikitext2_test` in `HSOS3/src/hsos_v2/benchmark_v2.py`, and `compute_perplexity` as called by `HSOS3/src/hsos_v3/benchmark_v3.py`.
- **Text:** Salesforce/wikitext `wikitext-2-raw-v1`, test split. Each row is stripped, rows under 40 characters are dropped, and rows are joined with a blank line until at least 32000 characters are collected. That gives 32,340 characters, text SHA-256 `cbfad240...fbc73d1`.
- **Tokens:** tokenized with the model's own tokenizer and no special tokens, keeping the first 1024 ids (ids SHA-256 `f71bc4ce...22560d2`).
- **Windows and math:** two independent 512-token windows, 511 predictions each, **1022 predicted tokens** in total. PPL is exp(sum of next-token NLL / 1022), with the NLL summed in float64.

Every runner scored the **same token ids**:
- **Native and reference:** both use `logprob_next` from the `score` output.
- **GGUF:** scored through `benchmarks/llama_ppl.c`, a small libllama program that gives each window a fresh context, so no KV or DeltaNet state carries over. The GGUF has the same 248,320-token vocabulary, and its own tokenizer reproduces all 1024 ids from the raw text exactly (`gguf_tokenizer_matches_ids: true`).
- **Why not `llama-perplexity`:** it tokenizes the text itself and scores only the second half of each window, which is not upstream's math.
- **Calibration:** our runners give 8.0154, within 0.12 percent of upstream's 8.0249. The remaining gap is consistent with float32 activations here against bf16 activations upstream.

### What else is and is not being compared

- **Memory is measured differently per runner.** The native runner maps the weights for the GPU only, so no CPU page-table entries exist and `ru_maxrss` is 0.34 GiB. That figure is meaningless here.
  - For native, "memory used" is page-cache residency of the model file, from `mincore()` over the mapping (13.12 GiB, every page), plus the process's private physical footprint (1.04 GiB: KV cache, DeltaNet states, scratch).
  - For llama.cpp and MLX it is `maximum resident set size` from `/usr/bin/time -l`, which already includes their weights. llama.cpp varied between 15.82 and 16.25 GiB across repeats. The previous round measured 16.68 GiB, so its max RSS moves from run to run.
- **The "16.08 GB 4-bit baseline".** That number is upstream's hard-coded `BASE["int4_gb"] = 16.08` in `HSOS3/src/hsos_v3/benchmark_v3.py`.
  - Upstream shows it in the "Disk (GB)" column of a "Dense 4-bit" row and lists that row as not fitting its 16 GB card.
  - It is not a measurement and not a file on this Mac. Against it, the native runner uses 15.2 GB in total, including KV cache and scratch.
  - The 4-bit build actually on this Mac is the Q4_K_XL GGUF used above.

## Changes

**1. Weights residency (both paths, no numeric change).**
- **Finding:** profiling showed about 0.18 s of every first forward pass was the GPU building its mapping of the 13 GB no-copy buffer on first use.
- **Change:** the engine now adds the weight windows to an `MTLResidencySet` at open and attaches it to the queue.
- **Effect:** load time grows by about 0.16 s, and exact-path first-token latency drops from 0.93 s to 0.80 s. All first-token figures in this report exclude load time for every runner.
- **Fairness check:** the llama.cpp first-token figure comes from `llama-completion --no-warmup`, so it could include llama.cpp's own first-use costs. `llama-bench`, which warms up first, gives pp42 at 72.3 tok/s, which is 0.581 s for the 42-token prompt. So a warmed baseline is no faster than the 0.587 s in the table, and `--fast-prefill` at 0.529 s still wins.
- **Check:** M3 parity numbers before and after are identical.

**2. `--fast-prefill` (opt-in, CLI flag or `ecq_set_fast_prefill` in the C ABI).** The exact path stays the default and is unchanged. The fast path does three things differently:
- **GEMM (`ecq_qgemm{4,3}_f{32,48,64}`):**
  - Weights are dequantized to half in threadgroup memory by all 128 threads, activations are staged as half, and accumulation is float32 `simdgroup_matrix`.
  - Tiles are 64 rows by 32, 48 or 64 tokens; the host picks the smallest that covers the chunk, so 42 tokens use one 48-token tile at 87.5 percent slot efficiency instead of 64 slots.
  - Deterministic split-K, with partials reduced in fixed order, applies to narrow outputs such as the 5120-row `down_proj`.
  - A profile with the MMA or the weight loads removed shows the kernel is bound by MMA throughput: about 5 TFLOPS on the filled tiles, about 4.4 TFLOPS effective at 42 tokens. That is the same regime as MLX's fp16 `quantized_matmul` (1.74 ms against 1.68 ms here on a 17408x5120 4-bit projection at 42 tokens).
- **DeltaNet (`ecq_deltanet_fast`):** the recurrent state stays in registers for the whole chunk (32 values per thread, 192 threadgroups) instead of making a device-memory round trip per token. Prefill time for the 48 DeltaNet layers drops from 43 ms to 8 ms.
- **Decode** uses the same kernels on both paths.

**`--fast-prefill` accuracy** (`python/tests/m3_compare.py`, against the MLX reference):

| case | positions | top-1 agree | top-10 set agree | max top-10 logit diff | gate |
|---|---|---|---|---|---|
| exact, identity plate | 42 | 42 / 42 | 42 / 42 | 1.8e-4 | < 1e-2, all top-1 |
| exact, random 3 % cartridge | 42 | 42 / 42 | 42 / 42 | 1.2e-4 | < 1e-2, all top-1 |
| exact, 885-token prompt | 885 | 885 / 885 | 885 / 885 | 2.8e-3 | < 1e-2, all top-1 |
| exact, random 3 % cartridge, 24 tokens | 24 | 24 / 24 | 24 / 24 | 8.0e-5 | < 1e-2, all top-1 |
| fast, random 3 % cartridge, 24 tokens (32-token tile, plate active) | 24 | 24 / 24 | 24 / 24 | 6.9e-3 | < 0.5, top-1 >= 98 % |
| fast, identity plate (48-token tile) | 42 | 42 / 42 | 41 / 42 | 2.3e-2 | < 0.5, top-1 >= 98 % |
| fast, 885-token prompt (64-token tiles) | 885 | 885 / 885 | 878 / 885 | 2.3e-1 | < 0.5, top-1 >= 98 % |

Fast-prefill PPL is 8.0157 against 8.0154 exact.

**3. Self-contained sidecars with pinned hashes.**
- **Files:** `tokenizer.json`, `tokenizer_config.json`, `chat_template.jinja`, `config.json` and `generation_config.json` are copied verbatim into `sidecars/qwen3.8-27b/`.
- **Native engine:** `ecq_open` checks them against the SHA-256 pins the `.ecqf` already carried (`provenance.sidecar_sha256`). It fails closed when a required file (`tokenizer.json`, `chat_template.jinja`) is missing, unpinned or mismatched, or when any other pinned file present in the folder is mismatched.
- **Reference runner:** applies the same check to the files transformers reads.
- **Tests:** `python/tests/test_sidecars.py` shows the helper, the native engine and the reference runner each refuse a copy with one flipped byte and a copy missing `tokenizer.json`.
- **Remaining `HSOS3/` users:** no runner, test of the runners, or benchmark reads `HSOS3/` any more. It is still needed only to wrap a fresh `.ecqf`, and by the two upstream-oracle tests (`m2_compare.py`, `test_reference_arch.py`), which import the official HS-OS numpy reference on purpose.

**4. Diagnostics.** `ECQ_PROFILE=1` prints GPU time per forward-pass section during prefill. Exact path at 42 tokens: qlinear 92 percent, DeltaNet 6 percent, everything else under 2 percent.

## Correctness chain

1. **M2 kernels vs the official numpy reference:** worst error 4.34e-5 on 17 cases (`reports/m2_report.md`).
2. **Reference runner vs Hugging Face `Qwen3_5ForCausalLM`.** The test model has random float32 weights, both layer types, GQA and partial RoPE. Max logit error is 1.25e-5, both for a full-sequence pass and for cached chunks `[5, 1, 1, 9, 1, 6]` (`python/tests/test_reference_arch.py`).
3. **Reference vs upstream on the real weights.**
   - On upstream's logged greedy `technical_explanation` sample (bf16, CUDA), the first 48 tokens are identical. The first difference is a near-tie: " mechanisms" at 21.873 against " weights" at 21.786.
   - WikiText-2 PPL is 8.0154 against upstream's 8.0249 on the same slice.
4. **Native vs reference, same token ids, every position:** see the table above (`python/tests/m3_compare.py`). The random cartridge moves logits by up to 0.65, so the plate path is genuinely active.
5. **Native greedy generation vs reference.** All 107 output ids on the `technical_explanation` prompt are identical, and so are all 256 on the benchmark prompt.
6. **Native tokenizer vs Hugging Face `tokenizers`.** 14 raw texts and 4 chat-templated prompts are id-for-id identical (code, CJK, emoji, combining marks, whitespace runs, special tokens) (`python/tests/test_tokenizer.py`).

## Native architecture (`native/`)

- **`src/kernels.metal`:**
  - `ecq_rotate`: Rademacher, FWHT, Butterfly plate.
  - `ecq_qmv4r2` / `ecq_qmv3r2`: decode matvec.
  - `ecq_qgemm4` / `ecq_qgemm3`: exact prefill, float32 `simdgroup_matrix`.
  - `ecq_qgemm{4,3}_f*` + `ecq_splitk_reduce` and `ecq_deltanet_fast`: the `--fast-prefill` path.
  - Model glue: int8 embedding, zero-centered and gated RMSNorm, bf16 dense matvec, causal conv1d + SiLU with rolling state, Gated DeltaNet recurrence, q/k norm + partial RoPE + KV append, gated GQA attention, SwiGLU.
- **`src/ecq_core.mm`:** read-only `mmap` wrapped by `newBufferWithBytesNoCopy`. The whole file is one buffer because `maxBufferLength` is 28.08 GiB; overlapping windows are implemented for smaller limits.
- **`src/ecq_engine.mm`:** the forward pass. One command buffer per token, or per prefill chunk of up to 128 tokens. It also handles:
  - the residency set
  - sidecar verification
  - `.ecpl` cartridge loading, verifying header CRC-32, payload CRC-32, SHA-256 and the base fingerprint
  - next-token log-probabilities in `score`
- **`src/ecq_tokenizer.mm`:** byte-level BPE with the model's own pre-tokenizer regex (ICU), plus the chat template with thinking disabled and content trimmed as Jinja `|trim` does.
- **`src/ectoquant_cli.c`:** the C CLI (`ectoquant run | score | tokenize`, `--fast-prefill`).

## Known gaps

- **Exact-path prefill** stays at 0.80 s by design: it is the bit-level reference path.
- **Decode headroom.** Decode runs at about 13.4 tok/s, roughly 170 GB/s effective. Remaining gaps:
  - 401 per-token rotation dispatches, which could be shared where modules have the same (in, seed) and no plate
  - the serial encoder's implicit barriers
  - DeltaNet state traffic during decode
- **Reed-Solomon repair** of `.ecpl` is not implemented natively; integrity is enforced by CRC-32 and SHA-256.
- **Sampling** is greedy only.
- **Tokenizer files in git.** The `sidecars/` files are third-party (Qwen release) and keep the upstream license. Republishing these files must preserve that upstream license.
