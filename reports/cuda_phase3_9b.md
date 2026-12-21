# CUDA phase 3: the Qwen3.5-9B runner ready for use on Windows

Machine: RTX 5080 16 GB (compute capability 12.0), i9-10850K, 64 GB, Windows 11, nvcc 13.0 for `sm_120` only, driver 621.47.
Model: `models/qwen3.5-9b/qwen3.5-9b.ecqf` (fingerprint `f566de22...2536`).
The runs used this file before the v0.1.0 re-wrap, which only added per-tensor SHA-256 hashes; the fingerprint was then `52881694...0e05`. The tensor bytes did not change (region SHA-256 `fdce4876...d15b` before and after), so the results apply to the published file. The raw JSON keeps the fingerprint the runs printed.
Since 2026-12-19 the published 9B is a newer build (fingerprint `48082950...`, attention requantized with GPTQ, same bit widths and kernels); the measurements here are of the first build and are kept as records.
Raw numbers: `reports/cuda_phase3_9b.json` (final session numbers; the pre outage columns are only in this
Markdown report).

Phase 2 left a correct but slow prompt read (112 tok/s), a float32 KV cache capped at 4096 tokens, no cartridges, no
sampler and no way to chat. Phase 3 had four goals, all met:
- batched prompt prefill;
- an fp16 KV cache with contexts past 4096;
- `.ecpl` cartridges with Shotgun stacking and Revolver swaps, with no base weight writes;
- a C DLL with sampling and `<|im_end|>` stops, used by `ectoquant chat` and `ectoquant serve`.

## Results at a glance

All numbers below were measured on the final build, in one session. Timings of the exe are three runs, median
shown; the VRAM sweep and the 30000 token run are single runs. The engine's own
memory (weights, KV cache, activations) is `engine`; `process` is what the process holds on the card.

| what | phase 2 | phase 3 |
|---|---|---|
| prompt read, 2048 tokens | 112 tok/s | **1434 tok/s** (12.8x) |
| prompt read, 4096 / 30000 tokens | (4096 was the limit) | **1383 / 1053 tok/s** |
| decode, greedy (exe, 23 token prompt, 128 new) | 125 to 127 tok/s | **124.8 tok/s** (124.8 to 124.9) |
| decode, greedy, Python engine, 512 new | none | **121.2 tok/s** |
| decode, sampled T0.7 p0.9 k40, Python engine | none | **115.9 tok/s** |
| decode, sampled T0.8 p0.95, Python engine | none | **109.9 tok/s** |
| longest context | 4096 | **262144** fits (13.0 GiB engine) |
| engine memory at 4096 context | 5186 MiB, f32 KV | **5090 MiB** fp16 KV (5218 MiB f32 KV) |
| device peak with the desktop, 23 token prompt, 4096 context | 6483 MiB | **6387 MiB** |
| engine memory at the default 32768 context | (not possible) | **6099 MiB** (process 6104) |
| KV cache | f32 | fp16 (f32 kept as `--kv-f32`) |

Verification:
- **Prefill:** batched prefill gives the same greedy tokens and argmax as a one token at a time read on all 12 runs.
  The logits pass the fixed gate with an f32 cache. **With the fp16 cache the gate fails on 5 of 6 prompts:** all
  5 exceed the 1e-3 top 10 threshold, and 2 of them (511 and 2048 tokens) also exceed the 5e-3 all logits
  threshold (details below).
- **Long context:** greedy equals Hugging Face on all five long prompts (511 to 6000 tokens) with both cache types.
- **Cartridges:** `identity.ecpl` gives logits bit identical to no cartridge. Clearing any stack returns bit
  identical base logits, so the base weights are never written.
- **End to end:** the Python engine test passes 21 of 21 (two checks were changed after the first run; see below),
  and the DLL test passes 23 of 23.
- **Windows smoke test:** `ectoquant doctor`, `ectoquant chat`, and the OpenAI and Ollama endpoints of
  `ectoquant serve` all answer.

## What was built

| file | content |
|---|---|
| `native/cuda/src/qlinear.cu`, `qlinear.cuh` | `ecq_qgemm`: tiled GEMM for passes of 8 or more tokens; cartridge stage lists (`set_stages`, `clear_stages`) |
| `native/cuda/src/engine.cu`, `engine.h` | split attention over any context, fp16 or f32 KV cache, cartridge apply, `set_token` and `copy_last_logits` for sampling |
| `native/cuda/src/ecpl.cpp`, `ecpl.h` | `.ecpl` reader and verifier (CRC-32, zlib inflate, SHA-256, fingerprint, per plate geometry) and the Shotgun stage stacking |
| `native/cuda/src/capi.cu`, `native/cuda/ectoquant.def` | `ectoquant.dll`: the `ectoquant.h` C ABI over the engine, with the sampler and stop ids |
| `native/cuda/CMakeLists.txt` | the `ectoquant` shared library target (static CUDA runtime; only system and VC runtime DLLs needed) |
| `native/cuda/tools/ecq_cuda.cu` | `--ecpl`, `--ecpl-refuse`, `--swap-test`, `--logits-out`, `--kv-f32`; `--ids-file` in the usage text |
| `native/src/ectoquant.h` | the step interface (reset, prefill, set_sampling, sample, step, position, max_ctx, is_stop, set_stop_ids) |
| `ectoquant/engine_cuda.py` | `CudaEngine`: renders the chat template, keeps the held ids for prefix reuse, and gives the same event stream as the MLX engine |
| `ectoquant/backend.py` | picks the CUDA engine for `qwen3_5` models and the MLX engine otherwise |
| `ectoquant/{cli,chat,server,doctor,models}.py` | Windows paths into `chat` and `serve`; a doctor row for the CUDA runner; model info from the engine |
| `pyproject.toml`, `uv.lock` | `tokenizers` and `jinja2` also install on Windows (four marker lines, hand edited; see below) |
| `python/tests/cuda_model_compare.py`, `cuda_qlinear_compare.py` | the `longctx` check against Hugging Face, and the GEMM and cartridge cases |

### Batched prefill

A pass of 8 or more tokens runs every qlinear as one tiled GEMM: 64 tokens by 128 rows per block. The packed weights
of each 32 column chunk are dequantized into shared memory once, and the next chunk loads into registers meanwhile.
It is float32 throughout (no tensor cores yet), and a token's result does not depend on the other tokens in its
chunk. Attention is split over key ranges with an online softmax and a merge kernel, so the context is bounded by the
cache, not by shared memory. The DeltaNet layers still run the recurrent rule token by token inside one kernel; a
chunked scan is left for later.

The DLL reads prompts in chunks of 512. Prompt speed by chunk size, at p2048: 128 gives 1147 tok/s, 256 gives 1352,
512 gives 1430 and 1024 gives 1539. 512 keeps activations small.

### fp16 KV cache and long context

K and V are stored as fp16, rounded to nearest; all attention arithmetic stays float32. `ectoquant chat` and `serve`
open a 32768 token context by default (`ECTOQUANT_CUDA_CTX` changes it). A prompt that does not fit is refused with a
message, and an answer is cut at the context end with a warning.

Memory and speed by context size (6000 token prompt, 64 new tokens):

| context | KV | engine | process | device peak | prompt tok/s | decode tok/s |
|---|---|---|---|---|---|---|
| 32768 | fp16 | 6099 MiB | 6104 MiB | 7395 MiB | 1354 | 120.7 |
| 131072 | fp16 | 9171 MiB | 9176 MiB | 10467 MiB | 1353 | 119.9 |
| 262144 | fp16 | 13267 MiB | 14153 MiB | 15444 MiB | 1350 | 112.9 |
| 131072 | f32 | 13267 MiB | 14202 MiB | 15493 MiB | 1345 | 116.8 |

The device peak includes about 1.3 GiB held by other desktop programs. A 262144 context (process 14153 MiB of the
card's 16276) fits only while other programs use less than about 2.1 GiB; here they used 1.3 GiB, leaving 0.8 GiB
free. 131072 leaves room.

A 30000 token prompt at context 32768 reads at 1053 tok/s and decodes at 106.9 tok/s.

### Cartridges (Revolver and Shotgun)

Loading a cartridge changes only the rotation stage list of each plated qlinear: angles `theta = base + delta` in a
separate device buffer. The quantized weights, scales and base angles are never written.
- **Shotgun:** for a stack, each cartridge applies the rotation it was trained as, `R_n(...R_2(R_1(x)))`. The base
  stages are undone between cartridges when the base angles are nonzero.
- **Atomic swap:** a refused file leaves the previous stack running.
- **Revolver:** a swap rebuilds the stage lists, drops the captured decode graph and resets the sequence. No reload
  is needed.

## Verification

### Batched prefill against one token at a time

Each prompt was read two ways: batched at chunk 512, and one token per pass (chunk 1, the decode path). Then 32
greedy tokens were compared, and so were the logits behind each. The thresholds were fixed before the GEMM was
written: top 10 at most 1e-3, all logits at most 5e-3, every argmax equal, the same tokens.

| prompt | KV | top 10 max abs | all max abs | argmax | tokens | batched tok/s | chunk 1 tok/s | gate |
|---|---|---|---|---|---|---|---|---|
| chat 23 | fp16 | 4.35e-4 | 7.22e-4 | 32/32 | equal | 257 | 97 | PASS |
| chat 23 | f32 | 1.91e-5 | 5.08e-5 | 32/32 | equal | 272 | 96 | PASS |
| passkey 511 | fp16 | 1.29e-3 | 5.34e-3 | 32/32 | equal | 1296 | 97 | FAIL |
| passkey 511 | f32 | 2.29e-5 | 5.82e-5 | 32/32 | equal | 1304 | 98 | PASS |
| passkey 2048 | fp16 | 1.24e-3 | 5.89e-3 | 32/32 | equal | 1247 | 93 | FAIL |
| passkey 2048 | f32 | 8.20e-5 | 4.96e-4 | 32/32 | equal | 1277 | 97 | PASS |
| passkey 6000 | fp16 | 1.01e-3 | 1.81e-3 | 32/32 | equal | 1182 | 97 | FAIL |
| passkey 6000 | f32 | 4.20e-5 | 6.94e-5 | 32/32 | equal | 1176 | 97 | PASS |
| summary 2048 | fp16 | 1.37e-3 | 1.85e-3 | 32/32 | equal | 1255 | 94 | FAIL |
| summary 2048 | f32 | 3.62e-5 | 5.15e-5 | 32/32 | equal | 1250 | 93 | PASS |
| summary 6000 | fp16 | 2.25e-3 | 2.25e-3 | 32/32 | equal | 1197 | 94 | FAIL |
| summary 6000 | f32 | 2.29e-5 | 6.01e-5 | 32/32 | equal | 1194 | 106 | PASS |

(The speeds in this table come from the slow period described under "Speed after the outage"; the timing tables
above are the final speeds.)

**What this means:**
- With the f32 cache, batched prefill matches one token at a time within 1e-4 on the top 10 and within 5e-4 on
  all logits, on every prompt.
- With the fp16 cache, tokens and argmax are always equal, but 5 of 6 prompts exceed the top 10 threshold, by up to
  2.25x, and the 511 and 2048 token passkey prompts also exceed the all logits threshold (5.34e-3 and 5.89e-3).
- An earlier run on the same kernels before the outage, batched at chunk 256, failed 2 of 4 fp16 prompts (511
  and 2048 tokens, the same values as above) and passed the 23 and 6000 token ones.
- The thresholds were not moved.
- **A hypothesis, not tested:** the two paths differ by f32 rounding (about 1e-5). When a K or V value lies near an
  fp16 rounding boundary, that difference flips its rounding, which is worth up to half an fp16 step (about 5e-4
  relative). That would put fp16 batched against fp16 chunk 1 at the size of the fp16 cache's own error against
  Hugging Face (next table).
- f32 stays available as `--kv-f32` (exe) for anyone who needs the tighter match.

The DLL test checks the same thing through the C ABI: one token prefill and batched prefill give the same ids, the
same top 10 order, and a max abs logit difference of 1.45e-4 (fp16 cache, 23 token prompt).

### Long context against Hugging Face

The reference is the upstream `Qwen3_5ForCausalLM` (transformers 5.22, torch 2.11 cu128, float32, TF32 off, eager
attention). It is built from the same `.ecqf`, and its qlinear passes a self check before use. It ran on the GPU only
after the engine runs had finished.
- **Thresholds:** the phase 2 logit gate, top 10 at most 1e-2 and all logits at most 5e-2, over the rows up to the
  first stop.
- **Tokens:** HF greedy with its own cache must give the same tokens.

| prompt | tokens | fp16 top 10 / all | f32 top 10 / all | greedy equal | HF peak |
|---|---|---|---|---|---|
| passkey | 511 | 1.32e-3 / 3.31e-3 | 1.72e-5 / 5.25e-5 | yes | 6286 MiB |
| passkey | 2048 | 1.41e-3 / 3.66e-3 | 4.20e-5 / 6.49e-5 | yes | 6895 MiB |
| passkey | 6000 | 7.71e-3 / 9.46e-3 | 6.29e-5 / 1.21e-4 | yes | 11519 MiB |
| summary | 2048 | 2.40e-3 / 5.13e-3 | 6.10e-5 / 5.21e-4 | yes | 6895 MiB |
| summary | 6000 | 3.36e-3 / 5.42e-3 | 1.95e-4 / 3.90e-4 | yes | 11519 MiB |

All five pass for both caches, at chunk 512 (the shipped setting). The same runs at chunk 256 also passed earlier.
Prompts past 6000 tokens were checked for speed and memory only: the float32 reference does not fit beside them.

### Cartridges

Each run used the 23 token chat prompt and 32 greedy tokens, with logits saved and compared byte for byte.
- **identity:** `identity.ecpl` gives logits bit identical to no cartridge.
- **Clear:** clearing identity, or clearing cartridge A, returns bit identical base logits (the exe's `--swap-test`
  clears and reruns in the same process).
- **Reload:** reloading the same stack gives the same bits. A swap takes 0.023 s for identity and 0.046 s for A.
- **Refusals:** A, then four bad files refused, gives logits bit identical to A alone.
- **Order:** A then B differs from B then A, as rotations do not commute.
- **Stack limit:** eight copies of A stack to 16 stages; a ninth is refused (18 stages, at most 16) and the eight
  keep running.
- **Refusal checks:** each bad file is refused with a message:
  - payload CRC-32 mismatch;
  - another base model's fingerprint;
  - an unknown module;
  - a plate whose geometry does not match.
- **Base build:** base logits are bit identical to the build from before the outage.

Speed (exe, 128 new tokens, three runs, median). The last two columns are the same binaries before the outage:

| stack | prompt tok/s | decode tok/s | before: prompt | before: decode |
|---|---|---|---|---|
| none | 301 | 124.8 | 304 | 124.9 |
| identity | 303 | 124.7 | 304 | 124.9 |
| A | 300 | 118.5 | 302 | 118.6 |
| A + B | 300 | 115.2 | 300 | 115.6 |
| A x 8 (16 stages) | 290 | 87.8 | 289 | 87.8 |
| none, f32 KV | 305 | 124.8 | 304 | 124.9 |
| p512, none | 1463 | 122.0 | 1464 | 122.5 |
| p2048, none | 1434 | 122.1 | 1437 | 122.4 |
| p4096, none | 1383 | 122.0 | 1393 | 121.9 |
| p4096, A | 1384 | 114.6 | 1383 | 115.9 |

### The DLL and its sampler

`ectoquant.dll` exports 25 functions and needs only system and VC runtime DLLs. The DLL test checks:
- open, the context limit and the default stops (`<|endoftext|>` and `<|im_end|>`; `<|im_start|>` is not a stop);
- greedy `ecq_generate_ids` and the step API, both equal to the exe's ids;
- the JSON log fields;
- one token prefill against batched prefill;
- the identity cartridge;
- T=1 with a tiny top_p, and top_k=1, both equal greedy;
- seeds: the same seed repeats, another seed differs;
- a custom stop id;
- refusals with messages, a bad cartridge leaving the stack unchanged, a bad handle, and close.

It passes 23 of 23. JSON log of one run: first token 0.079 s, peak RSS 4.83 GiB, engine 5.08 GiB on the card.

| decode through the DLL (ctypes, 23 token prompt) | tok/s | before the outage (noted at the time; that log was overwritten) |
|---|---|---|
| greedy, step API | 124.3 | 124.8 |
| greedy, `ecq_generate_ids` | 118.5 | 119.3 |
| T0.8 p0.95 | 112.8 | 112.9 |
| T0.7 p0.9 k40 | 118.9 | 116.2 |

The sampler runs on the host over the full 248320 logits with SSE2. Cost per call:

| setting | ms |
|---|---|
| greedy | 0.012 |
| T0.8 | 0.630 |
| T0.8 p0.95 | 0.781 |
| T0.7 p0.9 k40 | 0.289 |

Distribution check: 60000 draws on the highest entropy logits row, against the exact distribution computed from the
same logits:

| setting | draws outside the exact support | total variation | chi square / dof |
|---|---|---|---|
| T1.0 | 0 | 0.0047 | 34.3 / 36 |
| T0.8 p0.95 | 0 | 0.0015 | 1.8 / 4 |
| T1.5 p0.9 | 0 | 0.0042 | 25.4 / 26 |
| T0.7 k40 | 0 | 0.0024 | 13.7 / 15 |
| T1.2 p0.8 k20 | 0 | 0.0027 | 3.2 / 3 |

### The Python engine, chat and server

Chat template: `CudaEngine` renders the model's `chat_template.jinja` with jinja2 and gets token ids identical to
Hugging Face `apply_chat_template` in all 10 cases tried, with thinking off and on:
- one user turn;
- system and multi turn;
- thinking history;
- tools and a call (336 tokens);
- unicode.

The end to end test (`CudaEngine` on the DLL, 8192 context) passes 21 of 21:
- the prompt and the greedy ids equal the exe's;
- a chat turn ends on `<|im_end|>`;
- thinking gives reasoning and then an answer;
- string stops;
- seeds;
- cancel, and greedy after a cancel;
- a tool call is parsed;
- a tool loop turn reuses the held ids;
- the context limit cuts an answer and refuses an over long prompt;
- identity, a refused cartridge, cartridge A, and clearing.

Two checks were changed after the first run, which had passed 18 of 20:
- **Reuse:** the first version expected the second chat turn to reuse the first turn's ids, and it failed (0
  reused). The 9B template renders an earlier assistant turn without its `<think>` block, while the generated ids
  contain `<think>\n\n</think>\n\n`, so the held ids are never a prefix of the next prompt. The check now asserts
  that a chat turn reads its history fresh (and gives the same answer as a fresh read). A new check asserts full
  reuse in a tool loop, where the template keeps the turn as generated: 307 of 307 held ids were reused with
  thinking off, and 366 of 366 with thinking on.
  - **Consequence:** in plain multi turn chat, every turn rereads the whole history (at about 1300 tok/s); only tool
    loops skip it.
- **Thinking:** the first version asked the sky question with thinking on and 1500 tokens, and got 1500 tokens of
  reasoning with no answer. It now asks "What is 17 + 25?" with 4000 tokens: 213 tokens, answer "42".
  - The original sky question with greedy decoding and 4000 tokens still ends with no answer. The reasoning repeats
    "Wait, I can make it even simpler" until the limit.
  - With sampling (T0.6 p0.95 k20, three seeds), it finishes twice, at 3253 and 2146 tokens, and hits the 4000 limit
    once.
  - So with this model, thinking under greedy decoding can loop. Without a `generation_config.json`, the runner
    defaults to greedy; a client that turns thinking on should also send a temperature.

Windows smoke test, from the repo `.venv`:
- **doctor:** reports the CUDA runner row as YES (RTX 5080, runner built).
- **chat:** answers "Paris" to one piped question and exits at end of input.
- **serve, on 127.0.0.1:11434:** each of these answered:
  - `/health`, `/`, `/v1/models`, `/api/tags`, `/api/version`, `/api/show`;
  - `/v1/chat/completions` plain, streamed with sampling (ending in `[DONE]`), with a tool call (`get_weather`,
    `{"city": "Oslo"}`), and with `reasoning_effort` high (answer and `reasoning_content`);
  - Ollama `/api/chat`, and `/api/generate` streamed;
  - a malformed body, which gets an HTTP 400 JSON error.

## Speed after the outage

A power cut stopped the first end to end run. Afterwards:
- No git locks or half written files were found, and `git fsck` was clean.
- The build was up to date, so nothing was rebuilt.
- For a while after the reboot, the same binaries ran slower: exe decode 96.7 tok/s, Python engine 106.5 (the end
  to end test's 512 token speed record), and the DLL step API about 108 (noted at the time; that log was
  overwritten). Logits stayed bit identical to the earlier build.
- During that period the GPU showed P0, SM 2790 to 2900 of 3090 MHz, no power, thermal or hardware slowdown, and the
  driver's "Reliability" clock event active.
- Later the same day the numbers were back to the earlier ones: three runs of base decode at 124.8 to 124.9.
- The cause was not identified.

All final speed tables come from that later session, except the prefill gate's speed columns, which are marked.
The pre outage columns in the exe and DLL tables agree with the final numbers within 1.2 percent, except the DLL T0.7 p0.9 k40 row (116.2 before, 118.9 after).

## Departures, limits and what is not done

- **fp16 prefill gate:** 5 of 6 fp16 prompts exceed the fixed batched against chunk 1 threshold, though tokens and
  argmax are equal (above).
- **Chat prefix reuse** works for tool loops only, because of the 9B template (above).
- **No tensor cores yet:** the GEMM is float32 SIMT. The DeltaNet prefill is still the recurrent rule per token.
- **No C++ tokenizer:** the DLL takes ids; the Python layer renders and tokenizes. The text based C functions
  (`ecq_generate`, `ecq_tokenize`, `ecq_score_ids`, MTP) return -1 with a message on the CUDA library.
- **Sampling defaults:** greedy unless a request sets a temperature, since the model folder has no
  `generation_config.json`.
- **Thinking control:** the template has one thinking switch, so effort low, high and xhigh all mean "on".
- **`uv.lock`:** uv 0.9.12 here is older than the lock's writer. `uv lock` rewrote unrelated markers, so the four
  marker lines for `tokenizers` and `jinja2` were edited by hand instead, and `uv lock --check --offline` passes.
- **Not rerun in this phase:** the Mac (MLX and Metal) path. Imports were checked with `jinja2` and `tokenizers`
  absent: `ectoquant.cli`, `server`, `backend`, `doctor` and `models` import, so Linux and Mac keep `doctor` and the
  "cannot run" message. `python -m unittest discover -s tests` passes (24 tests, 1 skipped).
- **Not done:** the 27B on CUDA, wikitext-2 perplexity, token equality with the Metal runner, WSL2
  and the plate backward kernel (on hold).

## Reproduce

Run from the repo root. `PY` is a Python with torch (CUDA), transformers 5.22 or newer and tokenizers. Never run the
engine and the reference on the GPU at the same time.

```
cmd /c "native\cuda\build.bat"
PY -B python/tests/cuda_model_compare.py ids --model-dir models/qwen3.5-9b --prompt "Explain in two sentences why the sky is blue." --out ids.txt
native/cuda/build/ecq_cuda.exe generate models/qwen3.5-9b/qwen3.5-9b.ecqf --ids-file ids.txt --max-new 128 --ignore-eos --json base.json
native/cuda/build/ecq_cuda.exe generate models/qwen3.5-9b/qwen3.5-9b.ecqf --ids-file ids.txt --max-new 32 --ignore-eos --logits-out base.f32 --json base.json
native/cuda/build/ecq_cuda.exe generate models/qwen3.5-9b/qwen3.5-9b.ecqf --ids-file ids.txt --max-new 32 --ignore-eos --ecpl models/qwen3.5-9b/identity.ecpl --swap-test --logits-out ident.f32 --json ident.json
cmp base.f32 ident.f32
PY -B python/tests/cuda_model_compare.py ids --model-dir models/qwen3.5-9b --prompt "(a long prompt)" --out long.txt
native/cuda/build/ecq_cuda.exe generate models/qwen3.5-9b/qwen3.5-9b.ecqf --ids-file long.txt --max-new 32 --ignore-eos --chunk 512 --ctx 8192 --logits-out long.f32 --json long.json
PY -B python/tests/cuda_model_compare.py longctx --model models/qwen3.5-9b/qwen3.5-9b.ecqf --ids-file long.txt --engine-json long.json --engine-logits long.f32 --stop 248044,248046 --report longctx.json
.venv/Scripts/python.exe -m ectoquant doctor
.venv/Scripts/python.exe -m ectoquant chat
.venv/Scripts/python.exe -m ectoquant serve --port 11434
```
