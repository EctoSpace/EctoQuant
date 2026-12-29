---
license: apache-2.0
base_model: Qwen/Qwen3.5-9B
base_model_relation: quantized
pipeline_tag: text-generation
language:
- en
tags:
- quantized
- 4-bit
- ectoquant
---

# Qwen3.5-9B EctoQuant

Qwen3.5-9B at 4.02 quantized body / 4.48 whole-file bpw, as one checkable EctoQuant file of 4.67 GiB. Before rounding,
each block of weights is rotated (random signs + blockwise Hadamard + a 2-stage Givens plate at angle zero) so no
single value sticks out; a runner rotates the small input vector instead of the weights. The file format, the tools and
every measurement are on GitHub: [EctoSpace/EctoQuant](https://github.com/EctoSpace/EctoQuant).

Qwen3.5-9B has the same text architecture as Qwen3.8-27B (three Gated DeltaNet layers, then one gated full-attention
layer, repeated), at about a third of the size. It is the EctoQuant model for 8 to 16 GB GPUs and for Macs with
16 GB of memory.

This is the second build (2026-12-19): its attention and DeltaNet weights were requantized with GPTQ instead of
round-to-nearest, at the same bit widths, which cut its perplexity gap to BF16 from +10.5% to +3.9% and raised
HumanEval and GSM8K by 5 and 6.5 points. Size, speed and kernels are unchanged; the fingerprint is new.

On Windows with an NVIDIA RTX 50 series GPU, the EctoQuant CUDA runner chats with it, serves it to other apps over
OpenAI and Ollama compatible APIs, and loads cartridges. On an RTX 5080 it reads prompts at about 1,270 to 1,430 tokens
per second and writes about 112 to 125 tokens per second (depending on GPU boost clock), in about 6 GiB of GPU memory
at a 32,768 token context.

On an Apple silicon Mac the EctoQuant Metal runner does the same with the same file. On a 48 GB M4 Pro it writes
38.3 tokens per second and reads a 982 token prompt at 266 tokens per second, with 7.3 GiB resident at a 32,768
token context (first build; this build decodes at about the same speed in the task runs below).

## Files and official hashes

These files are **unsigned**. Per-tensor and sidecar SHA-256 hashes detect accidental corruption and sidecar drift,
not publisher authenticity (an attacker who replaces the whole file can also recompute its internal hashes). To check
authenticity, compare the file SHA-256 or the fingerprint printed at load (or by `inspect_ecqf.py --deep`) against a
trusted hash such as the official values below:

| file | size | official hashes | what it is |
|---|---|---|---|
| `qwen3.5-9b.ecqf` | 4.67 GiB (`5,017,177,728` bytes) | header fingerprint `48082950afb730d011270fa401d0f6390732a55aeabb24c950ab80b958167364` (1,038 per-tensor SHA-256 hashes); file SHA-256 `3c14fdb13c9b366107ff6a23138f8470b4bd008431eec7630e59047259d0ce15` | the model |
| `identity.ecpl` | 4.5 KiB (`4,652` bytes) | bound to `48082950afb730d0...` (200 plates); file SHA-256 `d4861ec787d39a40abc71f9282c991cc562c19ce555c42bc9610b37a3aa6ca6f` | an all-zero cartridge: loading it changes nothing, so it tests cartridge loading |
| `qwen3.5-9b.sidecars/` | 12.2 MiB | pinned inside `.ecqf` (`provenance.sidecar_sha256`) | tokenizer, configuration, chat template and sampling defaults |

The model file pins the SHA-256 of every tokenizer file and every tensor; a runner refuses a modified or mismatched
tokenizer sidecar or cartridge. `generation_config.json` holds the sampling defaults the Qwen3.5-9B card recommends for
thinking mode (temperature 1.0, top_p 0.95, top_k 20); the base release ships none, so it is not pinned. Send
`temperature: 0` (or `--temperature 0` in `chat`) for greedy decoding.

## How it was made

Built in two steps with the author's HS-OS v3 code (source unreleased; this file can be independently checked and run
from the GitHub repository, but not rebuilt from it):

1. The first build (fingerprint `f566de22...`): HS-OS v3 conversion, then a re-wrap with mandatory per-tensor SHA-256
   hashes (`python/wrap_ecqf.py`).
2. This build: the 104 attention and DeltaNet linears requantized with rotated GPTQ from the original BF16 weights
   (`Qwen/Qwen3.5-9B` at revision `c202236235762e1c871ad0ccb60c8ee5ba337b9a`), at the bits and rotations the first
   build stores, by `experiments/qwen35_9b/attn_gptq.py`. Every other tensor is copied byte for byte. Calibration for
   this step: 64 WikiText-2 training windows and 32 windows of Python standard-library source, 384 tokens each (the
   set used for the Qwen3.8-27B v2 file). With `SOURCE_DATE_EPOCH=1797681600` the step reproduces this file's
   SHA-256 from its stored codes.

What the file holds:

- MLP weights: rotated GPTQ, 4-bit, groups of 128.
- Attention and DeltaNet weights: rotated GPTQ, groups of 128; 4-bit for `v_proj`, the first layer and the last two
  layers, else 3-bit.
- Output head: 4-bit rotated round-to-nearest. Token embeddings: 8-bit per row.
- Every rotated weight except the output head carries a 2-stage Givens plate (butterfly-style, strides 64 and 1,
  4-dimensional blocks) at angle zero: the slot a cartridge fills.
- Calibration of the first build: 64 WikiText-2 training windows and 64 windows of Python source, 384 tokens each.
- Every layer passed the conversion gate (block output cosine 0.990 or more, relative error 0.14 or less); no
  threshold was relaxed.

Note: `provenance.hf_revision` is `null` in the manifest because the original conversion did not record the base
commit hash; the revision of the weights used in step 2 is in `ecqf.source.attention_from`.

## Measured on the first build (RTX 5080, PyTorch, 2-window slice)

| | this file | original BF16 |
|---|---|---|
| size | 4.67 GiB | 17.98 GiB (includes the vision tower) |
| WikiText-2 perplexity, first 1,024 test tokens (1,022 predictions), windows of 512 | 9.725 (+8.7%) | 8.944 |
| GPU memory with the model loaded | 4.71 GiB | |

Greedy answers to a coding prompt, a strict-JSON prompt and a short explanation were all correct (the code answer
reached the 400-token limit inside its usage example); the JSON parsed.

## Measured against GGUF baselines (M4 Pro, full WikiText-2 test split)

Same 289,618 token ids (567 windows of 512) through every file, 95% intervals from a paired bootstrap over windows.
Baselines are the unsloth GGUF files run in llama.cpp (build 12359). BF16 is the original weights in GGUF form.

| file | size | perplexity (lower is better) | against BF16 |
|---|---|---|---|
| BF16 (GGUF) | 16.69 GiB | 9.725 | baseline |
| llama.cpp `Q4_K_M` | 5.29 GiB | 9.871 | +1.5% |
| llama.cpp `IQ4_XS` | 4.81 GiB | 9.825 | +1.0% |
| **this file** | **4.67 GiB** | **10.108** | **+3.9% (about +3.8% to +4.1%)** |
| first build (`f566de22...`) | 4.67 GiB | 10.750 | +10.5% (about +10.2% to +10.8%) |

**This file is the smallest of the four and still behind both llama.cpp files on perplexity.** llama.cpp `IQ4_XS` is
3% larger and about 2.9% lower in perplexity (paired interval 2.7% to 3.1%). Against the first build, perplexity fell
6% (paired ratio 0.940, 95% interval 0.938 to 0.943, 561 of 567 windows lower). Both builds used WikiText-2 train in
calibration, which favours them on this test; on GSM8K reference answers, text outside the calibration set, the gain
over the first build is about half as large (3% lower NLL per token).

Real tasks, greedy, chat template with reasoning off, the same items through each runner (the Metal runner for the
EctoQuant files, llama-server for `IQ4_XS`); exact McNemar tests on the paired items:

| suite | items | this file (95% CI) | first build | llama.cpp `IQ4_XS` (95% CI) | this file against `IQ4_XS`, paired |
|---|---|---|---|---|---|
| HumanEval pass@1 | 164 | 88.4% [83.5, 92.7] | 83.5% | 86.0% [80.5, 90.9] | 11 more right, 7 more wrong, p 0.48 |
| GSM8K, 512-token cap | 200 | 89.5% [85.0, 93.5] | 83.0% | 88.5% [83.5, 92.5] | 8 more right, 6 more wrong, p 0.79 |

On tasks this file and `IQ4_XS` are level within chance. Against the first build: HumanEval 12 gained and 4 lost
(p 0.077), GSM8K 19 gained and 6 lost (p 0.015); 12 of the 19 GSM8K gains had hit the 512-token cap in the first
build. No `Q4_K_M` or BF16 task runs. Raw results: `experiments/qwen35_9b/results/attn_gptq/` (this file) and
`reports/qwen35_9b_eval/` (first build and baselines).

## Measured (RTX 5080, EctoQuant CUDA runner)

Windows 11, driver 621.47, runner built with CUDA 13.0 (`sm_120`), and WSL2 Ubuntu 22.04 with CUDA 12.8 (`sm_120`).
`ecq_cuda.exe` is the command-line tool; the Python engine is what `ectoquant chat` and `serve` use. Exe speeds are the
median of three runs; Python engine speeds, the 30,000-token prompt and memory figures are single runs. The broader
first-build sweep (30k prompt, cartridge stacks, sampled decode and VRAM sweep up to 262k) shares the exact same bit
widths, layout and kernels; on this build, 2k / 4k prompt reading and greedy decode were re-measured at 2,782 MHz of
3,090 MHz max SM clock (`90%` boost), scaling proportionally with clock speed.

| | |
|---|---|
| prompt reading (exe), 2,048 / 4,096 tokens, this build (2,782 MHz SM) | 1,271 / 1,258 tokens per second |
| writing, greedy (exe), this build (2,782 MHz SM) | 112.1 tokens per second |
| prompt reading (exe), 2,048 / 4,096 / 30,000 tokens, first build (3,090 MHz SM) | 1,434 / 1,383 / 1,053 tokens per second |
| writing, greedy, exe / Python engine, first build (3,090 MHz SM) | 124.8 / 121.2 tokens per second |
| writing with cartridges loaded (exe: 1 / 2 / 8 cartridges, first build) | 118.5 (-5%) / 115.2 (-8%) / 87.8 (-30%) tokens per second |
| writing, sampled, Python engine (temp 0.7, top_p 0.9, top_k 40 / temp 0.8, top_p 0.95, first build) | 115.9 / 109.9 tokens per second |
| GPU memory of the runner, 4,096 / 32,768 (default) / 131,072 token context | 5.0 / 6.0 / 9.0 GiB |
| longest context that fits on a 16 GB card | 262,144 tokens (13.0 GiB for the runner) |

What was checked on this build (Windows 11 and WSL2, with bit-identical logits across both platforms):

- `python/inspect_ecqf.py --deep` passes (`10,562` checks passed, `0` failed, all `1,038` per-tensor SHA-256 hashes
  verified), and `identity.ecpl` passes `inspect_ecqf.py --base` (`603` checks).
- Greedy tokens equal those of Hugging Face `transformers` on the same weights on the 23-token chat prompt (chunk 256
  and chunk 5) and on 2,048, 4,096 and 6,000-token passkey prompts. Top-10 logits stay within `2.44e-4` with `--kv-f32`
  (f32 KV cache, well below the `1e-3` gate; worst stage relative diff `3.21e-6`). With the default fp16 KV cache,
  greedy tokens match on every prompt while top-10 logits exceed `1e-3` (`6.84e-3` prefill / `1.79e-3` decode on the
  23-token prompt; `1.06e-2` at 2,048 tokens, `2.69e-3` at 4,096 tokens, `2.00e-3` at 6,000 tokens).
- `identity.ecpl` with `--swap-test` gives logits bit-identical to running without a cartridge (`cmp` identical on both
  Windows 11 and WSL2), proving base weights are never modified.
- `ectoquant doctor`, `ectoquant chat` (default fp16 KV and `--kv-f32`, plus greedy Python, strict JSON and explanation
  prompts) and `ectoquant serve --ecpl identity.ecpl` all load fingerprint `48082950...` and answer cleanly.
- Also checked on the first build: batched prefill matches single-token prefill across 6 prompts (511 to 6,000 tokens),
  and the chat template renders token ids identical to `transformers`' `apply_chat_template`, with and without tools and
  thinking.

## Measured (48 GB M4 Pro, EctoQuant Metal runner)

macOS, runner built with `make -C native`, greedy, single runs at a load average of about 1. The speed and memory rows
are from the first build; in the HumanEval and GSM8K runs this file decoded at a median 37.5 and 36.7 tok/s against
37.1 and 37.0 for the first build (machine load not recorded).

| | |
|---|---|
| prompt reading, 982 tokens (exact / `--fast-prefill`) | 266 / 286 tokens per second |
| writing, greedy | 38.3 tokens per second |
| memory resident, 4,096 / 32,768 (default) token context | 5.3 / 7.3 GiB |

What was checked:

- `python/inspect_ecqf.py --deep` passes (`10,562` checks passed, `0` failed, all `1,038` per-tensor SHA-256 hashes
  verified in 3.66 s), and the tokenizer files match the hashes pinned in the model file.
- `identity.ecpl` passes `inspect_ecqf.py --base` (`603` checks); `ectoquant serve` loads it and answers. On the first
  build it gave output tokens, text and top-10 logits bit identical to running without a cartridge.
- The MLX reference and the native Metal runner agree on this file per 512-token window to 8e-7 (relative NLL).
- `ectoquant chat` and `serve` verify the file on first start and print the header fingerprint at load.
- First build: a 32,768-token context gave the same tokens as a 4,096-token context, and incremental prefill matched
  batch prefill.

## Run it on Windows (NVIDIA)

Needs an RTX 50 series GPU with 8 GB or more (`sm_120` measured; `sm_80`/`sm_86`/`sm_89` compile but are
**UNTESTED**), CUDA 13.0, Visual Studio 2022 or newer with C++ tools, and [uv](https://docs.astral.sh/uv/). On Linux
and WSL2, build with `bash native/cuda/build.sh` (CUDA 12.8+, CMake 3.24+; see `docs/TRY_IT.md` section 9b in the
GitHub repository).

```
native\cuda\build.bat
uvx --from huggingface_hub hf download EctoSpace/Qwen3.5-9B-EctoQuant --local-dir models\qwen3.5-9b
uv run ectoquant doctor
uv run ectoquant chat
```

`uv run ectoquant serve` starts a local loopback-only server (`127.0.0.1:11434`, no CORS headers by default, bare
cartridge names only over HTTP; pass `--cors-origin` or `--kv-f32` if needed).

## Run it on a Mac (Apple silicon)

Needs 16 GB of memory or more, Xcode command-line tools (`xcode-select --install`), and [uv](https://docs.astral.sh/uv/).

```
make -C native
uvx --from huggingface_hub hf download EctoSpace/Qwen3.5-9B-EctoQuant --local-dir models/qwen3.5-9b
uv run ectoquant doctor
uv run ectoquant chat --model models/qwen3.5-9b
```

`uv run ectoquant serve --model models/qwen3.5-9b` starts the same local server as on Windows.

## Check the file

Any platform can verify every tensor hash and sidecar pin (stdlib Python only, `10,562` checks):

```
python3 -B python/inspect_ecqf.py models/qwen3.5-9b/qwen3.5-9b.ecqf --deep
```

## Known limits

- Text only: the image and video parts of Qwen3.5-9B are not included.
- With the default fp16 KV cache on the CUDA runner, greedy tokens match Hugging Face `transformers`, but top-10 logits
  exceed the project's pre-set 1e-3 gate (on the first build, up to 2.25e-3 in batched vs single-token prefill and
  7.71e-3 against `transformers`; on this build, up to 1.06e-2 against `transformers` on a 2,048-token passkey prompt).
  Pass `--kv-f32` (or `ECTOQUANT_KV_F32=1`) for float32 KV cache (within 2.44e-4 on this build).
- Cartridges are content-hash bound to this file (`48082950afb730d0...`); none have been trained for it yet. Cartridges
  built for the first build (`f566de22...`) or the earlier layout-only build are refused.
- The CUDA runner has been measured on an RTX 5080 (`sm_120`) under Windows 11 and WSL2 (Ubuntu 22.04) only;
  `sm_80`/`sm_86`/`sm_89` and native Linux are **UNTESTED**. The Metal runner has been measured on a 48 GB M4 Pro only.
- With thinking on, the model can repeat itself until the token limit. Under greedy decoding a long question never
  finished within 4,000 tokens; with the shipped defaults (temperature 1.0, top_p 0.95, top_k 20) it finished on 4 of 5
  seeds, at 3,528 to 3,641 tokens. The runner has no presence penalty.
- In plain multi-turn chat the runner re-reads the conversation each turn (~1,300 tok/s on RTX 5080, ~266 tok/s on M4
  Pro) because the chat template drops earlier thinking blocks; tool-call loops reuse the KV cache.

## License

Apache 2.0, the license of the base model [Qwen/Qwen3.5-9B](https://huggingface.co/Qwen/Qwen3.5-9B) (`LICENSE`).
