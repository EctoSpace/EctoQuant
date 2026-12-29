# EctoQuant

**EctoQuant: a 4-bit model file you can check, native runners verified token for token against independent references, and every measurement published, including the ones where llama.cpp wins.**

> **Why not GGUF?** For daily use, llama.cpp `IQ4_XS` is better at the same size and far faster on long prompts. Use
> EctoQuant if you need a file whose weights, tokenizer and adapters are hash-bound, or if you want the measurements.

**Where this came from (SCT).** SCT trained weights in low-rank spectral form. The memory arithmetic held; quality on
pretrained models did not (perplexity 49,665 at rank 1,024 on a 27B model, and 90% of the weight energy needs rank about
3,460 of 5,120). EctoQuant keeps full rank and rotates instead. The failed measurements are in [`docs/ORIGINS.md`](docs/ORIGINS.md).

What holds up in `v0.1.0`:
1. **A checkable single-file format (`.ecqf`) and native runners (Metal, CUDA, MLX)** with per-tensor SHA-256 hashes,
   pinned tokenizer sidecars, and verified greedy token agreement against independent references.
2. **One finding others can use today:** on Qwen4-35B-A3B, keeping the tiny 4-stream hyper-connection mixers at full
   precision takes a 4-bit build from perplexity 9.974 down to 8.231 (`experiments/qwen4/results/mlxcommunity_ablation.json`).
3. **Bitwise-identical speed mode (`--mtp`) on Qwen3.8-27B:** uses the checkpoint's own draft head for 1.44x to 1.50x
   faster decoding over EctoQuant's plain mode, checked token for token and logit for logit on every prompt.

## Quickstart

Requires [uv](https://docs.astral.sh/uv/) (`uv run ectoquant --version` prints `EctoQuant v0.1.0`).

> **Qwen3.5-9B on Apple silicon Mac (16 GB or more, 4.7 GiB download).** Also needs Xcode command-line tools
> (`xcode-select --install`). One line each:
>
> ```
> git clone https://github.com/EctoSpace/EctoQuant.git && cd EctoQuant
> make -C native
> uvx --from huggingface_hub hf download EctoSpace/Qwen3.5-9B-EctoQuant --local-dir models/qwen3.5-9b
> uv run ectoquant doctor
> uv run ectoquant chat --model models/qwen3.5-9b
> ```
>
> `make -C native` builds the C and Metal runner (if it stops with "missing Metal Toolchain", run
> `xcodebuild -downloadComponent MetalToolchain` once). On a 48 GB M4 Pro it writes about 38 tokens/s and reads a
> 982-token prompt at about 266 tokens/s, with 7.3 GiB resident at the default 32,768-token context. Numbers and checks:
> [`reports/metal_9b.md`](reports/metal_9b.md).

> **Qwen3.5-9B on Windows (NVIDIA RTX 50 series, 8 GB or more, 4.7 GiB download).** Also needs CUDA 13.0 and Visual
> Studio 2022 or newer with C++ tools. One line each in cmd or PowerShell:
>
> ```
> git clone https://github.com/EctoSpace/EctoQuant.git && cd EctoQuant
> native\cuda\build.bat
> uvx --from huggingface_hub hf download EctoSpace/Qwen3.5-9B-EctoQuant --local-dir models\qwen3.5-9b
> uv run ectoquant doctor
> uv run ectoquant chat
> ```
>
> Measured on Windows 11 with an NVIDIA RTX 5080 (`sm_120`): about 1,400 tok/s prompt reading and about 120 tok/s chat
> decoding in 6 GiB VRAM at 32,768-token context (up to 262,144 tokens on a 16 GB card). Linux works too
> (`native/cuda/build.sh`, see [`docs/TRY_IT.md`](docs/TRY_IT.md) section 9b): measured on WSL2 (Ubuntu 22.04) with
> the same RTX 5080 at about 105 tok/s; native Linux is **UNTESTED**. RTX 30/40 targets (`sm_80`, `sm_86`, `sm_89`)
> compile but are **UNTESTED** (tested hardware: one RTX 5080 and one M4 Pro Mac). Details:
> [`reports/cuda_phase3_9b.md`](reports/cuda_phase3_9b.md).

> **Qwen3.8-27B (24 GB Apple silicon Mac, 13.1 GiB download) or Qwen4-35B-A3B (48 GB Mac, 32 GiB download):**
>
> ```
> uv run ectoquant start
> ```
>
> `start`, `chat`, and `serve` check every tensor hash on first start (writing a `.verified.json` cache bound to file
> size, mtime, and header bytes `[64:128]`; the cache is a convenience, not a proof -- pass `--recheck` or run
> `python/inspect_ecqf.py --deep` any time) and print the model's header fingerprint at load. For Qwen3.8-27B via the
> direct C CLI with speed mode (`--mtp`):
>
> ```
> uvx --from huggingface_hub hf download EctoSpace/Qwen3.8-27B-EctoQuant --local-dir models
> make -C native
> uv run python -B python/inspect_ecqf.py models/qwen3.8-27b-v2.ecqf --deep
> native/build/ectoquant run --model models/qwen3.8-27b-v2.ecqf --mtp models/qwen3.8-27b-v2.mtp.ecqf --tokenizer-dir sidecars/qwen3.8-27b --prompt "Write a Python function is_prime(n)." --max-tokens 128
> ```

## Three language models and official fingerprints

Self-contained hashes prove a file is **intact** (not corrupted or partially modified), not who published it. Compare
the fingerprint printed at load (or by `python/inspect_ecqf.py --deep`) against the official fingerprints below:

| model | size | platform tested | runner | official header fingerprint / manifest hash | Hugging Face |
|---|---|---|---|---|---|
| **Qwen3.5-9B** | 4.67 GiB | M4 Pro (16+ GB Mac); RTX 5080 on Win11 and WSL2 (`sm_120`; `sm_80/86/89` and native Linux **UNTESTED**) | Metal / CUDA (`ectoquant chat`/`serve`) | `48082950afb730d011270fa401d0f6390732a55aeabb24c950ab80b958167364` (1,038 per-tensor hashes; file SHA-256 `3c14fdb13c9b366107ff6a23138f8470b4bd008431eec7630e59047259d0ce15`) | [EctoSpace/Qwen3.5-9B-EctoQuant](https://huggingface.co/EctoSpace/Qwen3.5-9B-EctoQuant) |
| **Qwen3.8-27B** | 13.12 GiB (+ 215 MiB MTP) | M4 Pro (24+ GB Mac) | Metal (`native/`, `ectoquant chat`/`serve`) | `691b4352771bca060a2315f52ed036c2cb1a01f11d0d8c0d66197f1c6dfc1623` (2,066 per-tensor hashes) | [EctoSpace/Qwen3.8-27B-EctoQuant](https://huggingface.co/EctoSpace/Qwen3.8-27B-EctoQuant) |
| **Qwen4-35B-A3B** (MoE, reads images) | 30.39 GiB (+ 0.8 GiB vision, 0.5 GiB MTP) | M4 Pro (48 GB Mac) | MLX (`ectoquant start`/`serve`, `experiments/qwen4/mlx_qwen4.py`) | manifest SHA-256 `72036e216360e770dc80f857f360ab13ac907229dc27b6cade4a70cbb9482f8c` (cartridge tensor fingerprint `bcf76e18d9f1918bc53578dc9feab4a38b1cd00a65238c88c6203ff3e9ec5eef`, 1,757 per-tensor hashes) | [EctoSpace/Qwen4-35B-A3B-EctoQuant](https://huggingface.co/EctoSpace/Qwen4-35B-A3B-EctoQuant) |

**Reproducibility disclosure:** The converter for the Qwen3.x files (`Qwen3.5-9B` and `Qwen3.8-27B`) is the author's
unreleased HS-OS code. Those `.ecqf` files can be independently checked and run from this repository, but not rebuilt
from it (the Qwen3.5-9B attention requantization, `experiments/qwen35_9b/attn_gptq.py`, also calls that code).
`Qwen4-35B-A3B` is fully reproducible from this repository via `experiments/qwen4/convert_qwen4.py`.

## Use it from other apps

`uv run ectoquant serve` exposes an OpenAI-compatible API (`http://127.0.0.1:11434/v1`) and an Ollama-compatible API
(`http://127.0.0.1:11434`) for Qwen3.5-9B (`qwen3.5-9b-ectoquant`), Qwen3.8-27B (`qwen3.8-27b-ectoquant`), and
Qwen4-35B-A3B (`qwen4-35b-a3b-ectoquant`). Stop Ollama first or pick another port (`--port 11435`).

**Security defaults (`v0.1.0`):**
- Binds to `127.0.0.1` only. Binding to a non-loopback `--host` is refused unless you explicitly pass `--allow-lan`
  (and prints a warning).
- Sends **no CORS headers by default** and enforces `Host` and `Origin` allow-lists (stopping browser cross-origin
  abuse and DNS rebinding). Pass `--cors-origin https://your-app.local` to opt in for a specific origin.
- Over HTTP, request `cartridges` fields accept **bare names only** (`^[A-Za-z0-9._-]+$`, no paths, no `..`, no `.ecpl`
  suffix), resolved strictly inside the local library folders. Request-body `folder` overrides are rejected over HTTP
  unless `--allow-request-folders` is set. Direct `.ecpl` file paths remain available on the CLI via `--ecpl`.
- Request bodies are capped at 16 MiB and numeric parameters are validated (returning HTTP 400 / 413 on bad input).

What was tested live on a 48 GB M4 Pro (with official `openai` / `ollama` Python SDKs and `curl`) and on Windows 11
RTX 5080: streaming and non-streaming answers on both APIs, multi-turn conversations, tool calls (`tools` in,
`tool_calls` out), thinking (`reasoning_content` / `thinking`), and client disconnect cancellation. Limits: one request
at a time; text only over HTTP; `--kv-f32` enables float32 KV cache on the 9B CUDA runner (default fp16 KV matches
greedy tokens but exceeds the 1e-3 top-10 logit gate on 5 of 6 prompts, up to 2.25e-3); Qwen3.8-27B defaults to an
8,192-token context on Macs under 36 GB and prints an expected wait warning before long prefills.

## Qwen3.5-9B

Qwen3.5-9B uses the same hybrid architecture as Qwen3.8-27B (three Gated DeltaNet layers, one gated full-attention
layer, repeated) in a 4.67 GiB `.ecqf` file: 4.48 bits per weight whole-file (4.02 quantized body). It runs on both
macOS (Metal) and Windows (CUDA `sm_120`).

- **This build (2026-12-19):** the attention and DeltaNet weights were requantized with GPTQ instead of
  round-to-nearest, at the same bit widths, so size, speed and kernels are unchanged and the fingerprint is new
  (`48082950...`; the first published build was `f566de22...`). Cartridges made for the earlier build do not load on it.
- **Speed (RTX 5080, CUDA runner, Windows 11 and WSL2):** on this build (measured at 2,782 MHz of 3,090 MHz max SM
  clock): 1,271 / 1,258 tok/s prompt reading (2k / 4k tokens) and 112.1 tok/s greedy decode (`ecq_cuda.exe`). On the
  first build (same bit widths, at 3,090 MHz boost): 1,434 / 1,383 / 1,053 tok/s prompt reading (2k / 4k / 30k tokens);
  124.8 tok/s greedy decode (`ecq_cuda.exe`) / 121.2 tok/s (`ectoquant chat`/`serve`); 6.0 GiB VRAM at 32k context.
- **Speed (M4 Pro 48 GB, Metal runner):** 266 tok/s prompt reading (982 tokens; 286 with `--fast-prefill`); 38.3 tok/s
  greedy decode; 7.3 GiB resident at 32k context (previous build; in the HumanEval and GSM8K runs this build decoded at
  a median 37.5 and 36.7 tok/s against 37.1 and 37.0 for the previous build).
- **Integrity & correctness:** 1,038 per-tensor SHA-256 hashes (`inspect_ecqf.py --deep`: 10,562 checks passed on
  macOS, Windows 11 and WSL2). On CUDA (Windows 11 and WSL2, bit-identical across both), greedy tokens match Hugging
  Face `transformers` on the same weights from 23 to 6,000 tokens (top-10 logits within 2.44e-4 with `--kv-f32`; with
  default fp16 KV, greedy tokens match on every prompt while top-10 logits reach 1.06e-2 at 2k, 2.69e-3 at 4k and
  2.00e-3 at 6k), and `identity.ecpl` is bit-identical to base with `--swap-test`. On Metal, the MLX reference and the
  native runner agree per window to 8e-7 (`identity.ecpl` checked bit-identical on the previous build).
- **Quality (full WikiText-2 test split, 289,618 predictions, same ids for every file):** BF16 9.725, llama.cpp
  `IQ4_XS` 9.825 (4.81 GiB), llama.cpp `Q4_K_M` 9.871 (5.29 GiB), **EctoQuant 10.108 (4.67 GiB, +3.9% over BF16)**;
  the first build was 10.750 (+10.5%). It is still the smallest and the highest of the four: llama.cpp `IQ4_XS` is
  about 2.9% better for 3% more bytes. The calibration text includes WikiText-2 train, so this test flatters the new
  build. On tasks (same items, greedy): HumanEval 88.4% and GSM8K 89.5%, against 86.0% and 88.5% for `IQ4_XS`, a
  difference within chance on paired items (exact McNemar p 0.48 and 0.79); the first build scored 83.5% and 83.0%.
  Details and intervals: [Qwen3.5-9B model card](hf_meta/qwen3.5-9b/README.md), raw files in
  `experiments/qwen35_9b/results/attn_gptq/` and `reports/qwen35_9b_eval/`.

## Qwen3.8-27B

Each block of weights is rotated before rounding (random signs + blockwise Hadamard + a 2-stage Givens plate at angle
zero, the cartridge slot), and the native Metal runner rotates the small input vector instead of de-rotating the
weights.

### Fair comparison (M4 Pro, 48 GB)

| | EctoQuant (`v2`) | llama.cpp UD-IQ4_XS | llama.cpp UD-Q4_K_XL | MLX 4-bit |
|---|---|---|---|---|
| file size | 13.12 GiB | 13.37 GiB | 16.45 GiB | 14.09 GiB |
| WikiText-2 perplexity, full test split (567 windows, lower is better) | **8.641** | 8.494 | 8.407 | 8.648 |
| decode speed, plain mode, tokens/s | 13.3 to 13.9 | 13.89 | 12.52 | 15.80 |
| decode speed with `--mtp` (speed mode), tokens/s | **19.2** | (not measured) | (not measured) | (not measured) |
| memory used | 14.16 GiB | 13.96 GiB | 17.04 GiB | 15.02 GiB |

Calibration note: GPTQ calibration used WikiText-2 train (plus Python source), and perplexity is scored on WikiText-2
test, which favours EctoQuant on WikiText relative to GGUF files calibrated on other corpora.

In plain words: EctoQuant matches MLX 4-bit's quality with a 7% smaller file, while llama.cpp's same-size `IQ4_XS`
still has slightly better perplexity and MLX is faster in plain mode. In speed mode (`--mtp`), EctoQuant decodes 1.44x
to 1.50x faster than its own plain mode (19.2 tok/s vs 13.3 tok/s, 85% to 89% draft acceptance across 24 prompts,
first-token time unchanged at 0.45 s) with output **bitwise identical** to plain mode. This is a speed-up over
EctoQuant's own plain mode, not a claim to be the fastest runner: llama.cpp and MLX (`MTPLX`) also support draft-head
speculative decoding, which was not measured on this Mac. Plain mode stays the default.

### Real tasks and long prompts (M4 Pro, 48 GB, reasoning off, no baseline runner on the same items)

| suite | items | EctoQuant v2 (95% CI) | notes |
|---|---|---|---|
| HumanEval | 164 | **93.9%** [90.2, 97.6] pass@1 | sandboxed tests; 97.9% MTP draft acceptance (20.3 tok/s) |
| GSM8K | 200 subset | **87.5%** [82.5, 92.0] | 512-token cap (20 of 25 misses hit cap); 95.9% MTP acceptance |
| Global-MMLU (5 languages) | 750 | **73.6%** | de 72.7, es 77.3, zh 72.7, ja 72.7, ar 72.7 |
| MMLU-Pro | 1,000 subset | **61.7%** [58.7, 64.7] | answer letter only, reasoning off |
| Passkey retrieval (4k / 8k / 16k) | 15 | **15/15** | **Long prompts are slow:** 63 s to first token at 4k (64 tok/s), **169 s at 8k** (48 tok/s), **564 s at 16k** (29 tok/s); llama.cpp Q4_K_XL is 100+ tok/s |

No baseline runner (BF16 or GGUF) was run on those real-task items, so they show capability, not quantization delta.
Every source file is listed in [`docs/TRY_IT.md`](docs/TRY_IT.md) and [`docs/results-20261204.md`](docs/results-20261204.md).

## Qwen4-35B-A3B

Qwen4-35B-A3B (35B total / 3B active MoE, 20B-entry n-gram table, image encoder, draft head) shrinks from 106 GiB BF16
to one 30.39 GiB `.ecqf` file (4-bit group 64 experts/attention, 4-bit group 128 n-gram table, full-precision
hyper-connection mixers, norms, router, embeddings, and output head).

Measured on an M4 Pro 48 GB (WikiText-2 test, 32 windows of 512 tokens = 16,352 predictions, same runner):

| | original BF16 | EctoQuant | mlx-community 4-bit (default conversion) |
|---|---|---|---|
| size | 106 GiB | **30.39 GiB** | 29.95 GiB |
| perplexity (lower is better) | 7.882 | **8.166 (+3.6%)** | 9.974 (+26.5%) |
| paired diff vs community 4-bit (95% bootstrap CI) | | **-18.1% [-20.8%, -15.5%]** (`dNLL -0.200 [-0.233, -0.169]`) | baseline |
| picks the same next token as BF16 | 100% | **84.3%** | 75.3% |
| writing speed, tok/s (128 to 4,096 prompts) | | 33 to 39 | 40 to 45 (4-bit lm_head) |
| peak memory | | 25.5 GiB | 23.6 GiB |

- **Reusable finding:** the default `mlx-community` build quantizes the 242 tiny 4-stream hyper-connection modules to
  4-bit. Restoring only those modules to BF16 drops its perplexity from 9.974 to **8.231**
  (`experiments/qwen4/results/mlxcommunity_ablation.json`).
- **Speed mode (`mtp --k 1`):** on **one prompt** (256 tokens, `experiments/qwen4/results/mtp_bench.json`), 80.3% of
  draft guesses were accepted and writing rose from 34.3 to 41.5 tok/s (1.21x), first token 0.12 s. Unlike Qwen3.8-27B,
  output is not token-identical (first 14 tokens match, then a bf16 tie diverges). `k=2` and `k=3` are not faster yet.
- **Vision side file:** matches the original encoder to 4e-6 relative error; encodes on CPU in ~7 s (on 4 small
  synthetic test images, 2 answers were fully right). Not measured yet: real tasks (MMLU-Pro, GSM8K, HumanEval),
  prompts over 8,192 tokens, or llama.cpp. Details: [`Qwen4-35B-EctoQuant-Research.md`](Qwen4-35B-EctoQuant-Research.md).

## Experiments

Everything below is experimental research built on top of the verified format, kept separate from the core runner claims.

### Skill cartridges (`.ecpl`, 2-stage Givens plates)

A `.ecpl` cartridge stores int8 angles for a **2-stage Givens plate (butterfly-style)** with strides 64 and 1, bound by
the base file's content-hash fingerprint. Because it has 2 stages rather than `log2(n)` stages, each coordinate mixes
with 3 others only (4-dimensional blocks, 4 angles each) -- closer in expressivity to RoAd or GOFT than to full BOFT.

- **Decode cost:** No measured cost on the Metal runner for one cartridge (Qwen3.8-27B). On the CUDA runner
  (Qwen3.5-9B), one cartridge costs about 5% decode speed (124.8 to 118.5 tok/s), two cost 8% (115.2), and eight cost
  30% (87.8; [`reports/cuda_phase3_9b.md`](reports/cuda_phase3_9b.md)).
- **Stability:** The training loss never went non-finite in any run. However, over-rotation still degrades general text
  silently without any training error (e.g., +67.5% WikiText perplexity at lr 1e-2 on Toyl, +0.336 nats on Qwen4
  `project_py_deep`, and smeared audio on Chopin plate v1), so every run requires a drift check.
- **Accuracy vs LoRA and prompts:** On Toyl (Qwen3.8-27B), without a forgetting guard the cartridge forgets less than
  LoRA, but with the same KL guard a same-size spread rank-1 LoRA learns more (81/120 vs 60/120) and forgets less
  (+0.4% vs +2.5% Python PPL; 1 seed each). Putting the language manual in the prompt beat every adapter (40/40 vs
  26/40 on the first 40 test programs), at 14x the prompt length. On Qwen4-35B-A3B (`experiments/revolver_proof/`),
  narrow style cartridges worked (0/10 to 7/10 and 8/10), repo-knowledge cartridges failed (1/10 to 4/10 with heavy
  drift), and stacking interfered (style dropped 7/10 to 4/10).
- **Training status:** `trainer/train_cartridge.py` is Mac-only (MLX) and experimental in `v0.1.0`. Automated health
  gates (`ectoquant train`) are deferred to `v0.2`.

### Audio and image plate demos (ACE-Step 1.5 and SDXL)

- **Audio (ACE-Step 1.5, 2B DiT, RTX 5080):** The same 2-stage Givens plate (1.52 MiB, 393,216 angles) was compared
  against a rank-64 LoRA (84.05 MiB, 112x more parameters; generation is +39% slower because ACE-Step weights are not
  pre-rotated). Two separate runs were made:
  1. *Private house clips (64 author-owned clips, `reports/audio_cartridge.md`):* plate came within 2.0% held-out loss
     of LoRA; in one unblinded listening pass by the author, the plate sounded more balanced and spectral mid-band
     energy matched the training clips closer than LoRA.
  2. *Public CC0 Chopin piano (`demos/audio/report.md`):* the same 1,600-step recipe (plate v1) sounded dull and
     smeared on the nocturne despite being within 1.6% of LoRA loss. The shipped demo (`plate.safetensors`, v2) is a
     gentler 400-step checkpoint picked by a spectral health check built after hearing v1 (6% higher held-out loss than
     LoRA). One unblinded listener is an anecdote; no blind test or same-size LoRA comparison has been run.
- **Images (SDXL, RTX 5080, `demos/image/`):** Trained on 34 CC0 National Gallery of Art still-life crops, the 3.06 MiB
  plate (785,920 angles) is **30x fewer parameters against a rank-16 LoRA** (88.75 MiB, 23.2M params; a rank-1 LoRA
  would be 1.8x the plate), took 2.5x longer to train (71 min vs 28 min), reached similar training loss (0.0933 vs
  0.0930), and leaked style on the no-trigger control prompt just like the LoRA. A ComfyUI loader node lives in
  `comfyui_ectoquant_plate/`.

## Prior work

Almost every technique in EctoQuant was published by others first.

| piece of EctoQuant | published first by others | what EctoQuant adds |
|---|---|---|
| Random signs + randomized Hadamard before rounding | [QuIP](https://arxiv.org/abs/2307.13304), [QuIP#](https://arxiv.org/abs/2402.04396), [QuaRot](https://arxiv.org/abs/2404.00456) | Packaged with per-tensor integrity hashes in `.ecqf` and native runners. |
| Second-order rounding (GPTQ) | [GPTQ (Frantar et al., 2022)](https://arxiv.org/abs/2210.17323) | Applied to rotated MLP and attention weights in the shipped files. |
| Activation-side rotation at inference, fused kernels, groups of 128 | [ParoQuant](https://arxiv.org/abs/2511.10645), [ButterflyQuant](https://arxiv.org/abs/2509.09679), [SpinQuant](https://arxiv.org/abs/2405.16406) | Independent Metal and CUDA runners verified token-for-token against reference implementations. |
| Orthogonal / pairwise Givens adapters on quantized or full-precision models | OFT, [BOFT](https://arxiv.org/abs/2311.06243), [GOFT](https://proceedings.mlr.press/v235/ma24a.html), [RoAd](https://arxiv.org/abs/2409.00119), [OFTv2 and QOFT](https://aclanthology.org/2025.emnlp-main.1627/) | 2-stage Givens plate (4-way blocks) reusing the quantizer's activation rotation slot, bound by weight-byte fingerprint to one exact base file. |
| Speculative decoding with checkpoint MTP draft head | DeepSeek-V3; [llama.cpp](https://github.com/ggml-org/llama.cpp/pull/22673), [MTPLX](https://github.com/youssofal/MTPLX) | Bitwise-identical greedy output checked per prompt against plain mode on Qwen3.8-27B. |
| Single-file model integrity | GGUF, safetensors, [OpenSSF model signing](https://blog.sigstore.dev/model-transparency-v1.0) | Per-tensor SHA-256 content hashes and pinned tokenizer sidecars checked before inference (complements publisher signing; no publisher signature yet). |

## Start here

| if you want to | read |
|---|---|
| run and check the models on Mac or Windows | [`docs/TRY_IT.md`](docs/TRY_IT.md) |
| see the release history and research changelog | [`CHANGELOG.md`](CHANGELOG.md) |
| understand the method and every result, including what failed | [`paper/whitepaper.md`](paper/whitepaper.md) |
| know the exact file format (`.ecqf` v1/v3 and `.ecpl` v1) | [`spec/FORMAT_SPEC.md`](spec/FORMAT_SPEC.md) |
| run Qwen3.5-9B on Windows (CUDA) or Mac (Metal) | [`reports/cuda_phase3_9b.md`](reports/cuda_phase3_9b.md), [`reports/metal_9b.md`](reports/metal_9b.md) |
| run Qwen4-35B-A3B (chat, images, speed mode) | [`experiments/qwen4/README.md`](experiments/qwen4/README.md) |
| train an experimental cartridge (Mac only) | [`trainer/README.md`](trainer/README.md) |
| know where EctoQuant came from (SCT -> HS-OS -> EctoQuant) | [`docs/ORIGINS.md`](docs/ORIGINS.md) |
| hear and see the demo plates trained on CC0 data (piano on ACE-Step, still-life on SDXL) | [`demos/`](demos/), and the Cartridges tab of the web page |
| see the results as a web page | open `site/EctoQuant/index.html` in a browser, or visit https://ectospace.com/EctoQuant/ |

---

## Reference for developers

Open format spec, standard-library Python tools, an MLX reference runner, a native macOS Metal runner, and a native
CUDA runner for EctoQuant models (`.ecqf` base models, `.ecpl` 2-stage Givens cartridges).

| path | what |
|---|---|
| `spec/FORMAT_SPEC.md` | the file format (version 1): `.ecqf` and `.ecpl` (v3 container used by Qwen4 is in `experiments/qwen4/ecq4_format.py`) |
| `ectoquant/` | `ectoquant` CLI (`doctor`, `models`, `start`, `chat`, `serve`, `--version`) and local API server |
| `experiments/qwen4/` | Qwen4-35B-A3B: reproducible converter, side-file extractor, MLX runner, checks and results |
| `python/inspect_ecqf.py` | verify `.ecqf` / `.hsos3` / `.ecpl` (stdlib only) |
| `python/wrap_ecqf.py` | lossless `.hsos3`/`.ecqf` wrap with mandatory per-tensor SHA-256 + identity `.ecpl` |
| `python/reference_runner.py` | MLX reference runner (top-10 logits, tok/s, peak RAM) |
| `native/` | `libectoquant.dylib` (Metal engine, C ABI), `ectoquant` CLI; `native/cuda/` (`ectoquant.dll` / `libectoquant.so`, `ecq_cuda.exe`) |
| `comfyui_ectoquant_plate/` | ComfyUI custom node for SDXL `.safetensors` 2-stage Givens plates |
| `benchmarks/` | fair baseline runner, full WikiText-2 scorer, real-task harness |
| `reports/` | milestone reports and measured results |
| `experiments/audio_cartridge/` | 2-stage Givens plate vs LoRA on ACE-Step 1.5 (PyTorch, CUDA); scripts only, private clips excluded |

### Tools and tests

```
uv run ectoquant --version
uv run ectoquant doctor
python3 -B python/inspect_ecqf.py PATH [--deep] [--base BASE] [--json OUT]
python3 -B python/tests/test_m1.py
uv run python -B -m unittest tests/test_models.py tests/test_cartridge_adapter.py
python3 -B python/tests/test_sidecars.py
python3 -B python/tests/m3_compare.py
```

Add `--fast-prefill` to `ectoquant run` / `score` for opt-in half-precision prefill (faster first token, not
bit-identical; see `native/README.md`).

### Sidecars and converter note

`sidecars/qwen3.8-27b/` and `sidecars/qwen3.5-9b/` hold verbatim copies of the tokenizer, chat template and config
files. Every runner checks them at load time against the SHA-256 hashes pinned inside the `.ecqf`
(`provenance.sidecar_sha256`) and refuses to start on a mismatch. These files come from the base Qwen model releases
and keep their Apache 2.0 license.

Model weights never go in git (see `.gitignore`). The author's earlier HS-OS v3 export (`HSOS3/`, read-only, not in
git) is needed only by the legacy oracle tests `m2_compare.py` and `test_reference_arch.py`, which import the author's
earlier HS-OS numpy reference.

## License

The code in this repository is licensed under the Apache License 2.0 (`LICENSE`, `NOTICE`). Model files derived from
Qwen models follow the Apache 2.0 license of their base models. The SDXL still-life plate (`demos/image/`) is a
Derivative of SDXL base 1.0 and is distributed under its CreativeML Open RAIL++-M license, use restrictions included
(`demos/image/LICENSE.md`). The ACE-Step piano plate (`demos/audio/`) is Apache 2.0; its base model, ACE-Step 1.5, is
MIT.

---

Support the work on [Buy Me a Coffee](https://buymeacoffee.com/bjorok). The author is open to remote roles in AI inference
and systems engineering: [ectospace.com](https://ectospace.com).
