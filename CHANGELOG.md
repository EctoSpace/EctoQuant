# Changelog

All notable changes to EctoQuant are documented here.

## Versioning Policy

EctoQuant uses two independent version tracks:

1. **Software & CLI (`v0.1.0`, SemVer):** tracks the `ectoquant` Python CLI/server (`ectoquant --version`), native
   Metal/CUDA runners, documentation, and verification tools.
2. **Binary File Formats (frozen integer versions):**
   - `.ecqf` v1 (`Qwen3.5-9B`, `Qwen3.8-27B`) and `.ecqf` v3 (`Qwen4-35B-A3B`): container headers, tensor alignment,
     and SHA-256 integrity layouts (`spec/FORMAT_SPEC.md`, `experiments/qwen4/ecq4_format.py`).
   - `.ecpl` v1: 2-stage Givens plate (butterfly-style) cartridge format, bound to the base file's content-hash
     fingerprint.

---

## [v0.1.0] - 2026-12-18 (Initial Public Release)

### Core Format & Runners
- **Three language models:**
  - `Qwen3.5-9B` (4.67 GiB `.ecqf`, 1,038 per-tensor SHA-256 hashes): runs on macOS Apple silicon (Metal, ~38 tok/s
    decode on M4 Pro) and Windows 11 NVIDIA RTX 50 series (`sm_120`, ~121-125 tok/s decode and ~1,400 tok/s prefill on
    RTX 5080).
  - `Qwen3.8-27B` (13.12 GiB `.ecqf` + 215 MiB MTP head, 2,066 per-tensor SHA-256 hashes): runs on macOS Apple silicon
    (24+ GB) via Metal CLI and `ectoquant chat`/`serve`, with bitwise-identical `--mtp` speed mode (1.44x to 1.50x
    faster than plain mode).
  - `Qwen4-35B-A3B` (30.39 GiB `.ecqf` + 0.8 GiB vision + 0.5 GiB MTP, 1,757 per-tensor SHA-256 hashes): runs on
    macOS Apple silicon (48 GB) via MLX (`ectoquant start`/`serve`). Reproducible converter included in
    `experiments/qwen4/convert_qwen4.py`.
- **CLI & Versioning:** Added `ectoquant --version` (`EctoQuant v0.1.0`), `ectoquant doctor`, `ectoquant models`,
  `ectoquant start`, `ectoquant chat`, and `ectoquant serve` (OpenAI + Ollama compatible APIs).
- **Platform notes:** Multi-arch CUDA builds (`sm_80`, `sm_86`, `sm_89`) are provided as build scripts and explicitly
  marked **UNTESTED** in `doctor` and `README.md`. Linux `native/cuda/build.sh` is measured on WSL2 with an RTX 5080
  (native Linux **UNTESTED**).

### Integrity & Security Hardening
- **Mandatory per-tensor SHA-256 hashes:** Upgraded `python/wrap_ecqf.py` to always compute and store per-tensor
  SHA-256 hashes and content-bound fingerprints. Re-wrapped `qwen3.5-9b.ecqf` losslessly (`10,562` checks in
  `inspect_ecqf.py --deep`, `1,038` per-tensor hashes) and regenerated `identity.ecpl`.
- **Verification on `chat` and `serve`:** Routed `ectoquant chat` and `ectoquant serve` through `start.verify()` and
  printed the header fingerprint at load. Bound `.verified.json` cache stamps to file size, mtime, and header bytes
  `[64:128]` (with `--recheck` to force a full re-hash).
- **Published official fingerprints:** Added official `.ecqf` header fingerprints and SHA-256 hashes to `README.md`
  and all Hugging Face model cards, and clarified that self-contained hashes verify a file is intact (not publisher
  identity).
- **Locked down `ectoquant serve`:**
  - Removed wildcard `Access-Control-Allow-Origin: *` default; no CORS headers are sent unless `--cors-origin` is
    explicitly set.
  - Added `Host` and `Origin` allow-list checks (HTTP 403) to block cross-origin browser abuse and DNS rebinding.
  - Restricted HTTP request `cartridges` selection to bare names (`^[A-Za-z0-9._-]+$`, no paths, `..`, or `.ecpl`),
    and disabled request-body `folder` overrides unless `--allow-request-folders` is set.
  - Added `Content-Length` validation with a 16 MiB body cap (HTTP 413), strict numeric parameter validation (HTTP
    400), and `--allow-lan` gating for non-loopback `--host`.
- **CUDA f32 KV option:** Exposed `--kv-f32` / `ECTOQUANT_KV_F32=1` in `chat`, `serve`, and `capi.cu` so users can
  enforce the 1e-3 top-10 logit gate on the 9B CUDA runner.
- **27B chat/serve ergonomics:** Enabled `ectoquant chat` and `serve` on `Qwen3.8-27B` with an 8,192-token default
  context on Macs under 36 GB and a prefill wait warning on prompts of 2,048+ tokens.

### Windows 11 (RTX 5080) and Intel Mac Fixes
- **`python/wrap_ecqf.py` on Windows and Linux:** `--mode copy` is now the default off macOS, and `--mode clone`
  falls back to copy there instead of crashing in `clonefile()`.
- **Reproducible wraps:** `wrap_ecqf.py` honours `SOURCE_DATE_EPOCH` for the `created_utc` stamps in the manifest and
  the identity `.ecpl` (the only time-dependent bytes), so two wraps of the same source are byte-identical and a
  published file SHA-256 can be reproduced from the `created_utc` its manifest records. Checked in `test_m1.py`. Qwen3.5-9B:
  `SOURCE_DATE_EPOCH=1797605267` re-wrapped the previous file into the first published `qwen3.5-9b.ecqf` `3c3fa343...`
  and `identity.ecpl` `8ca11bbc...`, checked on Windows; on an M4 Pro Mac the same command gives the same
  `identity.ecpl` bytes, so wraps reproduce across Windows and macOS. (The 9B has since been replaced; see below.)
- **`native/cuda/build.bat`:** honours `ECTOQUANT_CUDA_ARCHS` and passes the arch list on every run (default
  `120-real`), so unsetting the variable no longer leaves an earlier multi-arch list in `CMakeCache.txt`. Puts the
  Visual Studio Installer folder on `PATH` so `vcvars64.bat` no longer prints `'vswhere.exe' is not recognized`.
  `build.sh` also reads `ECTOQUANT_CUDA_ARCHS`.
- **Intel Mac and Linux in `doctor`:** an Intel Mac gets a NO row for Qwen3.5-9B with the reason and a summary that
  `.ecqf`/`.ecpl` files can still be verified there with `inspect_ecqf.py --deep`. The CUDA row is no longer NO on
  Linux, and `status` without a model points to `doctor` when this computer cannot run a model.
- **No register spills in the attention kernel:** `k_attn_split` uses `__maxnreg__(255)` on CUDA 12.4+ instead of
  `__launch_bounds__(256)`, which had pushed its `G = 1` instances to 40 registers and spilled 4 to 16 bytes. The
  build prints no ptxas warning for `sm_80` to `sm_120`; logits and speed on Qwen3.5-9B are unchanged (byte-identical).
- **Reports show the published fingerprint:** `reports/cuda_phase{1,2,3}*.md` name `f566de22...` (the first published
  9B, since replaced by `48082950...`) and note that their runs used the pre-re-wrap file (`52881694...`) with the same
  tensor bytes.
- **Licences of the plates:** the SDXL still-life plate is a Derivative of SDXL base 1.0 and is distributed under its
  CreativeML Open RAIL++-M licence, use restrictions included (`demos/image/LICENSE.md`, Hugging Face card and
  `LICENSE.md`), not Apache-2.0. ACE-Step 1.5, the base of the piano plate, is MIT, not Apache 2.0
  (`site/EctoQuant/ASSETS_LICENSES.md`, `hf_meta/`); the piano plate stays Apache-2.0.
- **SDXL plate repo renamed** to `EctoSpace/SDXL-StillLife-EctoQuant` (was `SDXL-CC0-StillLife-EctoQuant`), so the
  name no longer reads as a CC0 licence: CC0 is the training data, not the plate. `doctor`, the site link and the card
  title follow.
- **Qwen3.8-27B chat template:** `ectoquant chat` and `serve` with Qwen3.8-27B stopped at load with `unknown tag 'generation'` (measured on an M4 Pro Mac, where the 27B runs): its chat template marks earlier assistant turns with `{% generation %}`, a transformers tag the plain jinja2 renderer did not know. The renderer now handles it as transformers does, and `python/tests/test_tokenizer.py` compares multi-turn prompts (plain, reasoning and tool-call history) with transformers.
- **KV precision at load:** the CUDA runner's load line ends with `kv f32 (--kv-f32)` or `kv fp16`.
- **Qwen4 sidecar pins checked at load:** `mlx_qwen4.tokenizer()` (used by `ectoquant start`, `chat` and `serve`) now
  checks `tokenizer.json`, `chat_template.jinja` and `generation_config.json` against the hashes pinned in the
  `.ecqf` before reading them, and refuses an altered or missing file. Before, the Qwen4 runner did not check them,
  though the model card described this check as already in place. New `tests/test_qwen4_sidecars.py`.
- **Tests:** `python/tests/test_m1.py` picks the wrap mode by platform (20 checks). `tests/` is now a regular
  package, so an unrelated `tests` package in site-packages can no longer shadow it.
- **Chopin licence manifest:** `demos/audio/chopin_licence_manifest.json` (archive.org `musopen-chopin`, CC0 1.0, 94
  files with MD5 and SHA-256, 10 exclusions with reasons; uploader reduced to `musopen.org`).

### WSL2 Linux (RTX 5080) Fixes
Full Linux check on WSL2 (Ubuntu 22.04) with an RTX 5080 passed end to end (`build.sh`, `doctor`, `chat`, `serve`, and unit tests).
- **Linux dependencies:** `tokenizers` and `jinja2` are now installed on Linux (the CUDA runner needs them for `chat`
  and `serve`, which failed with `No module named 'tokenizers'`).
- **Linux build docs:** `docs/TRY_IT.md` section 9b covers CUDA 12.8+ from NVIDIA's repository (Ubuntu 22.04 ships
  11.5), CMake 3.24+ through `uv tool install cmake` (Ubuntu 22.04 ships 3.22), WSL2 driver notes, and keeping the
  model off `/mnt/c` (3 s load instead of 30 to 55 s). `doctor` names these requirements when the runner is not built.
- **`doctor` on WSL2:** the Qwen3.5-9B CUDA row is YES on WSL2 with an RTX 5080 and the runner built (the measured
  setup), shows `Linux (WSL2)` as the system, and stays UNTESTED on native Linux and other GPUs.
- **Getting Qwen3.5-9B on Windows and Linux:** `start` only downloads Qwen4-35B-A3B, so on a computer whose CUDA
  runner can run Qwen3.5-9B, `start`, `chat` and `models` without a model now print the one-line download command
  (and the build command when the runner is not built), instead of only "Qwen4-35B-A3B cannot run here" or "run start
  to get one".
- **Tests that crashed off macOS:** `tests/test_qwen4_plates.py` imported numpy before its MLX guard, so it errored on
  Linux and Windows; `ServerRequestTest` now runs there and was updated to the server lockdown (validated name lists,
  `folder` refused unless allowed, paths refused). `python/tests/test_sidecars.py` and `test_tokenizer.py` pick
  `sidecars/<name>` from `--model` (they always used the 27B folder), skip the Metal CLI and MLX checks where those
  cannot run, and gained CUDA runner checks: `ecq_open` accepts the shipped sidecars and refuses a flipped or missing
  `tokenizer.json`, and the CUDA runner's chat prompts match `transformers` (42 renderings, thinking off and on, tools).
- **`native/cuda/src/json.cpp`:** initialises two variables to silence GCC 11 `-Wmaybe-uninitialized` false positives.
- **Durations on a jumping clock:** the Python engines, the server, `start`, `inspect_ecqf.py`, `reference_runner.py`,
  the benchmarks and two compare tests measured durations with `time.time()`. On WSL2 the wall clock jumps by several
  seconds about every 33 s, which gave decode speeds of 190 tok/s and once `171000000000.0 tok/s`, and wrong or
  negative `eval_duration`/`total_duration` over the APIs. They now use `time.perf_counter()`.

### Curated Research & Fine-Tuning Milestones
- **From SCT to EctoQuant (`docs/ORIGINS.md`):** SCT trained weights in low-rank spectral form (`U diag(s) V^T`). On
  pretrained Qwen3.8-27B, rank-1,024 truncation collapsed quality (WikiText-2 perplexity 49,665; 90% of weight energy
  required rank ~3,460 of 5,120). Keeping full rank and applying random signs + blockwise Hadamard + rotated GPTQ
  brought Qwen3.8-27B `v2` to perplexity 8.641 at 13.12 GiB (matching MLX 4-bit at 7% smaller size, still behind
  llama.cpp `UD-IQ4_XS` at 8.494).
- **Qwen4 hyper-connection finding:** Ablating `mlx-community/Qwen4-35B-A3B-4bit` showed that restoring only the 242
  tiny 4-stream hyper-connection modules to BF16 reduced WikiText-2 perplexity from 9.974 down to 8.231. EctoQuant
  keeps those modules in BF16 and reaches 8.166 (-18.1% vs community default, 95% bootstrap CI `[-20.8%, -15.5%]`).
- **Cartridge (2-stage Givens plate) research:**
  - Evaluated 15 `.ecpl` cartridges on Qwen4 and Toyl runs on Qwen3.8-27B. Narrow style cartridges worked on Qwen4
    (0/10 to 7/10 and 8/10), while repository-knowledge cartridges failed (1/10 to 4/10 with heavy drift) and stacking
    degraded style (7/10 to 4/10).
  - Found that adding L2 regularization before Adam shrinks typical angles while leaving outlier angles, collapsing
    per-plate int8 scale (`max/127`) to ~3 quantization levels on the worst plate (16% of angles rounded to zero).
  - Audio demo (ACE-Step 1.5, CC0 Chopin piano): plate v1 (1,600 steps) sounded dull and smeared despite near-LoRA
    loss; shipped v2 stops at 400 steps based on a spectral health check.
  - Image demo (SDXL, 34 NGA CC0 still-life crops): 3.06 MiB plate (30x fewer parameters against a rank-16 LoRA; a
    rank-1 LoRA is 1.8x the plate), plus a ComfyUI custom node (`comfyui_ectoquant_plate/`).
- **Prior work attribution & naming:** Added full prior-art tables to `README.md`, `paper/whitepaper.md`, and the
  website (`QuIP`, `QuIP#`, `GPTQ`, `QuaRot`, `SpinQuant`, `ParoQuant`, `ButterflyQuant`, `OFT`, `BOFT`, `GOFT`,
  `RoAd`, `OFTv2`, `QOFT`), and clarified `.ecpl` as a "2-stage Givens plate (butterfly-style)" with 4-dimensional
  mixing blocks.

### Qwen3.5-9B: attention requantized with GPTQ (replaces the first published 9B)
- The 104 attention and DeltaNet linears of Qwen3.5-9B were requantized with rotated GPTQ from the original BF16
  weights, at the bits and rotations the file already stored (`experiments/qwen35_9b/attn_gptq.py`, HS-OS v3 code;
  pre-registered plan and result in `experiments/qwen35_9b/results/attn_gptq/`). Every other tensor is byte-identical.
  Same size, kernels and speed; new fingerprint `48082950...` (file SHA-256 `3c14fdb1...`, `identity.ecpl`
  `d4861ec7...`, `SOURCE_DATE_EPOCH=1797681600`). Cartridges for the first build (`f566de22...`) no longer load.
- Full WikiText-2 test split: 10.108, down from 10.750 (paired ratio 0.940 [0.938, 0.943], 561 of 567 windows lower);
  +3.9% over BF16, still above `IQ4_XS` (9.825, +2.9%) and `Q4_K_M`. Calibration includes WikiText-2 train; on GSM8K
  reference answers the NLL per token fell 3%.
- HumanEval 88.4% (was 83.5%) and GSM8K 89.5% (was 83.0%); `IQ4_XS` 86.0% and 88.5%, level on paired items (exact
  McNemar p 0.48 and 0.79).
- Checked on an M4 Pro Mac (Metal and MLX) and on an RTX 5080 (CUDA runner): 1,271 / 1,258 tok/s prompt reading (2k / 4k
  tokens) and 112.1 tok/s greedy decode, measured at 2,782 MHz of 3,090 MHz max SM clock.

### Qwen3.5-9B evidence (first published build)
- Full WikiText-2 test split (567 windows, 289,618 predictions, identical ids): BF16 9.725, `IQ4_XS` 9.825, `Q4_K_M`
  9.871, EctoQuant 10.750 (+10.5% over BF16, interval about +10.2% to +10.8%). EctoQuant is the smallest file and the
  worst in quality of the four; the card and README say so.
- HumanEval (164) and GSM8K (200): EctoQuant 83.5% and 83.0%, llama.cpp `IQ4_XS` 86.0% and 88.5%.
- Raw results: `reports/qwen35_9b_eval/`. Harness: `benchmarks/real_tasks_gguf.py` and new `--tokenizer-dir` and
  `--out-dir` options.

### Planned for v0.2 (Not in v0.1.0)
- One-command `ectoquant train` with decoupled decay, step-budget defaults, int8 clipping, and automated pass/warn/fail
  health gates (G1 to G8) calibrated across 3 seeds on Qwen3.5-9B, plus prompt-only baseline reporting.
- Tiled Metal attention prefill kernel to reduce Qwen3.8-27B long-prompt latency.
- CI-built signed/hashed `ectoquant.dll` and `libectoquant.so` release artifacts from tagged commits.
