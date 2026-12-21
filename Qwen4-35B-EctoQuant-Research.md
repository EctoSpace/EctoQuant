# Qwen4-35B-A3B in EctoQuant: research log, 2026-12-07 to 2026-12-08

Every number below comes from a file in `experiments/qwen4/results/` or `experiments/qwen4/work/` (logs). Nothing
in sections 1 to 5 is packed into an `.ecqf` file: those are measurements made by quantizing and immediately dequantizing the
weights ("fake quantization"), used to pick the recipe before the converter was written. Section 6 measures the converted file.

## 1. Source model

- Checkpoint: `Qwen/Qwen4-35B-A3B`, BF16, 55 files, 105.9 GiB, in `models/qwen4-35b-a3b-hf/` (gitignored).
  All 33 weight shards present, every file size equal to the Hugging Face listing.
- The partial second community MLX 4-bit copy (3 of 7 shards) was not used: quantizing an already
  4-bit file again would stack two rounding errors.
- Library support on 2026-12-08: transformers 5.27.0 has `qwen4_moe` (installed in `envs/qwen4`, gitignored);
  mlx-lm 0.32.2 (newest) has no Qwen4 model; the EctoQuant native runner supports none of the new parts.

### Architecture (from config.json and transformers `modeling_qwen4_moe.py`)

| Part | Value |
|---|---|
| Layers | 40 (every 4th is full attention with a sparse token indexer, the rest DeltaNet linear attention) |
| Hidden size | 2048, carried as 4 parallel hyper-connection streams (state width 8192) |
| Experts | 256 per layer, 8 chosen per token, width 512, plus one gated shared expert (width 512) |
| N-gram embedding | hashed 2- and 3-gram table injected at layer 1 (PLE), 128 shards of 1,250,028 x 128 |
| Indexer | token budget 2048: prompts up to 2048 tokens get dense attention |
| MTP head | 1 layer (speed mode, like the 27B) |
| Vision encoder | included (`model.visual`, 0.45B) |
| Vocabulary | 248,320, same BPE as Qwen3.5 / Qwen3.8 (tokenizer-compat/tokenizer.json works without custom code) |

### Where the parameters are (56.8B in total)

| Part | Parameters | Used per token |
|---|---|---|
| Routed experts | 32.2B | 8 of 256 experts, about 1B |
| N-gram table | 20.5B | a few rows (lookup only, no multiply) |
| Attention, DeltaNet, shared expert ("body" without experts) | 1.4B | all |
| Small tensors (router, norms, hyper-connection weights, PLE projections) | 0.4B | all |
| Embedding + output head | 1.0B | all |
| MTP head | 0.85B | speed mode only |
| Vision encoder | 0.45B | images only |

Consequence: about 3B weights are active per token, so decoding can be much faster than the dense 27B. The n-gram
table is huge but is only looked up, so it can live memory-mapped on the SSD.

## 2. Reference (BF16 weights, FP32 compute)

Script: `experiments/qwen4/ref_stream.py`. The BF16 model (114 GB) does not fit in 48 GB of RAM, so it runs one
decoder layer at a time with the official transformers modules; expert tensors and the n-gram table stay
memory-mapped BF16 and only the rows or experts in use are read.

| Check | Result |
|---|---|
| Streamed path vs official `Qwen4MoeTextModel.forward`, layers 0-3 (n-gram layer, DeltaNet, first attention layer) | max difference 0.0 (bitwise equal) |
| Patched expert loop vs original eager loop | max difference 0.0 |
| Greedy "The capital of France is" | " Paris. The capital of France" (about 10 s per token on CPU) |
| WikiText-2 test, first 32 windows x 512 | PPL **7.882** (388 s) |
| WikiText-2 test, full split, 580 windows x 512 (296,960 scored tokens) | PPL **9.643** (6,339 s) |

Protocol: `"\n\n".join(wikitext-2-raw-v1 test)`, no BOS, non-overlapping 512-token windows. Not comparable with the
27B numbers (different text slice and windowing).

## 3. Quantization study (fake quantization, 32 test windows, reference PPL 7.882)

Script: `experiments/qwen4/quant_eval.py`. "Body" = routed experts, shared expert, DeltaNet qkv/z/out, attention
q/k/v/o (33.62B parameters). Kept at BF16 in these runs: router, norms, hyper-connection weights, indexer, embeddings,
output head, n-gram table (unless stated). GPTQ calibration: 32 windows of WikiText-2 train (never the test text).
KL = mean KL(reference || quantized) per token; top-1 = share of positions where both pick the same next token.

| Run | Grid | Body bits per weight | N-gram bits | PPL | vs ref | KL per token | Top-1 agree | Core GiB | N-gram GiB |
|---|---|---|---|---|---|---|---|---|---|
| mlx4_g64 | MLX-style affine, BF16 scale + bias | 4.50 | 16 | **8.001** | +1.5% | 0.152 | 84.7% | 20.26 | 38.15 |
| gptq4_g64 | affine, f16 scale + offset | 4.50 | 16 | 8.078 | +2.5% | **0.128** | **86.7%** | 20.26 | 38.15 |
| rtn4_g64_zp | zero-point (range forced to include 0) | 4.50 | 16 | 8.208 | +4.1% | 0.167 | 84.3% | 20.26 | 38.15 |
| mlx4_g64_ngram4 | as mlx4_g64 | 4.50 | 4 (g128) | 8.018 | +1.7% | 0.155 | 84.3% | 20.26 | **10.13** |
| mlx4_g64_ngram2 | as mlx4_g64 | 4.50 | 2 (g128) | 8.277 | +5.0% | 0.217 | 82.9% | 20.26 | 5.36 |
| gptq3_g128 | affine | 3.25 | 16 | 9.676 | +22.8% | 0.468 | 74.2% | 15.36 | 38.15 |
| rtn3_g128 | affine | 3.25 | 16 | 10.613 | +34.6% | 0.607 | 69.3% | 15.36 | 38.15 |

"Core GiB" = quantized body + BF16 small tensors + BF16 embedding and head (MTP and vision not included).

### Findings

1. 4-bit works: +1.5% PPL with plain MLX-style rounding.
2. The n-gram table can go to 4 bits almost for free (+0.2% PPL on top of the body), shrinking it from 38.2 GiB to
   10.1 GiB. 2 bits costs another 3.3%.
3. GPTQ at 4 bits follows the original model more closely (KL 16% lower, top-1 2 points higher) but its WikiText
   PPL is 1% worse than plain rounding. Not a clear win at 4 bits.
4. 3 bits is not usable yet: +34.6% with rounding, +22.8% with GPTQ.
5. The min-max (affine) grid beats a grid forced to include zero (8.001 vs 8.208 at the same size).
6. This MoE is more sensitive than the dense 27B (KL 0.15 at 4.5 bits). Hypothesis, not measured: small weight
   errors change which experts the router picks.

### Bugs found and fixed

- Experts that received no calibration tokens had an all-zero Hessian and were zeroed by GPTQ's dead-column rule,
  which made layer 1 produce NaN. Experts with fewer than 16 calibration tokens now use plain rounding.
  Routing is very uneven: with 8 calibration windows the median expert saw 35 to 64 tokens and some saw none.
- The first RTN grid forced the range to include zero; switched to min-max for RTN and GPTQ.

## 4. Recipe chosen for the first EctoQuant file

- Body: 4-bit affine, group 64, scale and bias per group (the mlx4_g64 grid; best PPL measured).
- N-gram table: 4-bit, group 128, memory-mapped.
- Router, norms, hyper-connection weights, indexer, small projections: BF16.
- Embedding and output head: kept BF16 in the first build (section 6).
- Expected sizes: core about 20 GiB, n-gram table about 10 GiB.

## 5. Files

| Path | Content |
|---|---|
| `experiments/qwen4/ref_stream.py` | streamed reference (check, run, greedy) |
| `experiments/qwen4/quant_eval.py` | fake-quantization study (rtn, gptq, mlx grids; n-gram bits) |
| `experiments/qwen4/summarize.py` | results table with size estimates |
| `experiments/qwen4/results/*.json`, `summary.md` | one file per run |
| `experiments/qwen4/work/ref/`, `ref_full/` | reference summaries and final hidden states (gitignored) |
| `experiments/qwen4/work/*.log` | run logs (gitignored) |

## 6. The EctoQuant file (2026-12-08)

Converter `experiments/qwen4/convert_qwen4.py` (3.4 to 5.9 minutes on the Mac), container `experiments/qwen4/ecq4_format.py`
(EctoQuant v3: 128-byte header, tensors on 16 KiB boundaries, JSON manifest with SHA-256 per tensor), quantizer
`experiments/qwen4/ecq_quant.py`, runner `experiments/qwen4/mlx_qwen4.py` (MLX 0.32.4; reuses mlx-lm's DeltaNet kernel
and 4-bit expert matmul).

| Item | Value |
|---|---|
| File | `models/qwen4-35b-a3b.ecqf`, 32,633,583,474 bytes (30.39 GiB), 1,757 tensors |
| Sidecars | `models/qwen4-35b-a3b.sidecars/` (tokenizer.json, chat template, generation config; SHA-256 pinned in the manifest) |
| Body | 4-bit affine g64 in MLX layout, EctoQuant clip-search quantizer |
| N-gram table | 4-bit affine g128, memory-mapped, rows read per token |
| Kept BF16 | router, norms, hyper-connection weights, DeltaNet a/b and conv, PLE projections, embedding, output head |
| Left out | MTP head, vision encoder (added later as sidecars, section 9) |

### Correctness

`experiments/qwen4/check_layers.py`: every MLX layer, run with the original BF16 weights on the reference input of
window 0, matches the FP32 transformers reference (error of each layer's update 0.04% to 1%, no outlier layer).
Results in `results/check_layers.json`.

### Quality (32 windows, BF16 reference PPL 7.882)

| File | Quantizer | PPL | KL per token | Top-1 agree |
|---|---|---|---|---|
| EctoQuant, `mx.quantize` codes | MLX | 8.181 | 0.168 | 84.0% |
| **EctoQuant, clip-search codes (kept)** | EctoQuant | **8.166** | **0.160** | **84.3%** |

The clip search lowers weight error 11% against `mx.quantize` on a test matrix. FP32 activations instead of BF16 give
8.144 (`mx.quantize` file), so the runner's BF16 activations cost about 0.5%.

### Speed (M4 Pro 48 GB, MLX, 128 new tokens, greedy, warm-up at each prompt length)

| Prompt tokens | Time to first token | Prefill tok/s | Decode tok/s |
|---|---|---|---|
| 128 | 0.24 s | 526 | 36.0 |
| 512 | 0.78 s | 653 | 38.7 |
| 2048 | 3.08 s | 665 | 32.9 |
| 4096 | 6.41 s | 640 | 34.9 |

Source `results/ecqf_ecq_bench.json`. An earlier run without per-length warm-up showed 22 tok/s at 4096: that was
MLX compiling kernels for the first long prompt (a repeated 4096 run gave 36.9 tok/s, and decode steps take 25.4 ms at
512 and 25.7 ms at 4096 context). Load time 18 to 26 s, peak memory 25.5 GiB. For comparison, EctoQuant's 27B model: 13.7 tok/s decode, 64 tok/s prefill at 4k.

## 7. Against the community MLX 4-bit build

`mlx-community/Qwen4-35B-A3B-4bit` (29.95 GiB including its vision tower), run through the same runner.
Two layout facts had to be handled: it fuses `block_inject_weight` into `input_mix_weight_down` (260 rows) and stores
the Qwen (1 + w) norms pre-shifted. Its n-gram rows were checked against the BF16 original (4-bit noise only).

| Build, parts restored to the original BF16 | PPL | KL | Top-1 |
|---|---|---|---|
| mlx-community 4-bit as downloaded | 9.974 | 0.421 | 75.3% |
| + embedding and output head | 9.770 | 0.399 | 76.8% |
| + PLE projections and DeltaNet a/b | 9.925 | 0.416 | 75.4% |
| + hyper-connection weights (242 modules) | 8.231 | 0.187 | 81.8% |
| + all of the above | 8.212 | 0.166 | 84.3% |
| **EctoQuant file** | **8.166** | **0.160** | **84.3%** |

Finding: at the same size (30 GiB), the community build loses 26.5% perplexity against BF16, and almost all of it
comes from quantizing the hyper-connection weights (the 4-stream mixers). The EctoQuant file keeps those at BF16
(they are small) and loses 3.6%.

Speed of the community build in the same runner: decode 40.9 / 44.8 / 42.0 / 39.9 tok/s and prefill 261 / 372 / 279 /
358 tok/s at 128 / 512 / 2048 / 4096 prompt tokens, peak 23.6 GiB (`results/mlxcommunity_bench.json`). That run used
the old 16-token warm-up, so its prefill numbers are understated; decode is comparable (36 to 39 for EctoQuant vs 40
to 45 for the community build, which reads a 4-bit output head instead of a BF16 one). A clean back-to-back speed
comparison was not run.

## 8. llama.cpp GGUF Q4_K_M (community build, 33.6 GiB)

The installed llama.cpp (Homebrew build 12359) refuses it: "unknown pre-tokenizer type: 'qwen4'". Not measured.
This comparison needs a llama.cpp build with Qwen4 support and is not measured here.

## 9. Vision and MTP sidecars (2026-12-08)

Extracted from the BF16 checkpoint by `experiments/qwen4/extract_sidecars.py` into `models/qwen4-35b-a3b.sidecars/`:

| File | Size | Contents |
|---|---|---|
| `vision.ecqf` | 855 MiB | image encoder (27 blocks, width 1152, merger to 2048), BF16 as in the checkpoint, 333 tensors |
| `mtp.ecqf` | 492 MiB | MTP head (one full-attention MoE layer with hyper-connections, input fusion, own stream mixer); experts, shared expert and attention 4-bit g64 (EctoQuant quantizer), rest BF16, 52 tensors |
| `preprocessor_config.json`, `config.json` | small | image preprocessing and full model config |

The main file is unchanged. With the sidecars, the BF16 source is no longer needed to run anything.

### Vision

- **Encoder:** transformers' reference Qwen3.5 vision network with the Qwen4 weights from `vision.ecqf`, on CPU in
  float32 (about 10 s per image). It is the same network as Qwen4's own encoder: `check_vision.py` runs both on the
  same pixels (red circle, 196 image tokens). Relative error 4.4e-6, cosine 0.9999999 (`results/vision_check.json`).
- **Language side (`mlx_qwen4.py`):**
  - The image features replace the `<|image_pad|>` embeddings.
  - Full-attention layers use interleaved 3-axis M-RoPE (sections 11/11/10) for the prompt.
  - Decode resumes on 1-D positions shifted by the M-RoPE delta.
  - The n-gram PLE reads the raw token ids, image pads included, as transformers does.
- **Image prompts** (`results/vision_ask.json`, from `mlx_qwen4.py image-suite`; synthetic test images, greedy,
  thinking off; pass means the answer contains the expected words, a rule taken from the 27B vision test):

| Image | Question | Answer | Pass |
|---|---|---|---|
| red circle | describe in one sentence | "The image shows a simple, flat design of a red circle centered on a white background. ..." | yes |
| red circle | shape and color, few words | "circle" | no (color missing) |
| 5 blue squares | how many | "5" | yes |
| text "QX-4271" | read the text | "QX4171" | no (one digit and the dash wrong) |

- **Speed** (same file):
  - Encoder: 0.3 to 0.5 s per image once loaded. Loading it the first time takes about 10 s.
  - Prefill: about 0.5 s for a 230-token image prompt. The first image takes 14.6 s, which includes first-run
    kernel compilation.
  - Decode: 31 to 32 tok/s, about the same as text decode.
- **Encoder memory:** the CPU encoder must be freed before decoding. Left in memory, it cuts decode to
  6 tok/s.

Command:
```
python3 -B experiments/qwen4/mlx_qwen4.py image --image experiments/qwen4/work/vision_check/red_circle.png --question "Describe this image in one sentence."
```

### MTP (speed mode)

Greedy speculative decoding in `mlx_qwen4.py` (`generate_mtp`):

- **Drafting:** the head drafts k tokens from the main model's 4 streams.
- **Verification:** the main model checks the drafts in one pass.
- **Rejected drafts:** the DeltaNet, conv and n-gram states roll back to a snapshot and the accepted tokens are
  fed again. The KV caches are trimmed.

Results, 256 new tokens on a chat prompt, warm (`results/mtp_bench.json`, raw log `results/mtp_bench.log`):

| Mode | Decode tok/s | Drafts accepted | Tokens per main pass | Speed vs plain |
|---|---|---|---|---|
| plain | 25.3 | | 1.00 | 1.00x |
| MTP k=1 | 30.7 | 80.3% | 1.80 | **1.21x** |
| MTP k=2 | 17.5 | 62.8% | 2.26 | 0.69x |
| MTP k=3 | 25.8 | 44.5% | 2.32 | 1.02x |

- **The head is wired correctly:** 80% of single drafts are accepted, which a miswired head could not reach.
- **k=1 is the setting to use:** k=2 and k=3 lose time to the roll back. Every rejection costs a second main pass,
  because the DeltaNet state cannot be rewound one token at a time.
- **Next speed step:** keep the per-token DeltaNet states from the verify pass (a custom kernel). That would make
  rejections free.
- **Output vs plain greedy:** the speculative output matches plain greedy for the first 14 tokens, then departs at
  an exact bf16 tie: " Let" and " I" both have logit 21.25. A one-pass prefill of the plain model's own sequence
  also picks " I". This is a batch-versus-single-token rounding difference, not a bug.

Command:
```
python3 -B experiments/qwen4/mlx_qwen4.py mtp --k 1
```
