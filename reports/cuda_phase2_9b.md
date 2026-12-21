# CUDA phase 2: Qwen3.5-9B forward pass and greedy generation on the RTX 5080

Machine: RTX 5080 16 GB (compute capability 12.0, 84 SMs), Windows 11, nvcc 13.0 for `sm_120` only, MSVC 19.44.
Model: `models/qwen3.5-9b/qwen3.5-9b.ecqf` (fingerprint `f566de22...2536`). Raw numbers: `reports/cuda_phase2_9b.json`.
The runs used this file before the v0.1.0 re-wrap, which only added per-tensor SHA-256 hashes; the fingerprint was then `52881694...0e05`. The tensor bytes did not change (region SHA-256 `fdce4876...d15b` before and after), so the results apply to the published file. The raw JSON keeps the fingerprint the runs printed.
Since 2026-12-19 the published 9B is a newer build (fingerprint `48082950...`, attention requantized with GPTQ, same bit widths and kernels); the measurements here are of the first build and are kept as records.

Scope is the first part of phase 2 of the CUDA bring-up plan, aimed at the 9B: a native C++/CUDA forward pass,
checked layer by layer against PyTorch, then greedy generation with measured speed and memory. WSL2 and the
plate backward kernel are on hold until this works.

## What was built

| file | content |
|---|---|
| `native/cuda/src/engine.h`, `engine.cu` | `read_text_config` and `Engine`: loads every module, owns the KV cache and DeltaNet state, runs chunked prefill and one token decode (CUDA Graph) |
| `native/cuda/src/qlinear.cu`, `qlinear.cuh` | phase 1 qlinear plus a caller scratch overload (one shared rotation buffer for all 201 modules) and a decode matvec (below) |
| `native/cuda/tools/ecq_cuda.cu` | new `generate` subcommand: timings, memory, JSON, `--dump` of every stage for comparison |
| `python/tests/cuda_model_compare.py` | prompt tokenizer, Hugging Face reference, and the comparison with fixed thresholds |

Every shape comes from the `.ecqf` manifest's `text_config` at load: 32 layers, the ordered `layer_types` list (24
Gated DeltaNet, 8 full attention), hidden 4096, intermediate 12288, vocab 248320, 16 heads and 4 KV heads of 256,
DeltaNet 16 key heads and 32 value heads of 128, conv kernel 4, eps 1e-6. A missing key is an error. Every qlinear is
checked against those shapes when it loads.

Two values are not in the manifest: RoPE (`rope_theta` 1e7, `partial_rotary_factor` 0.25, so 64 rotary dims) and
eos. The engine reads them from the `config.json` sidecar next to the model, and only after its SHA-256 matches
`ecqf.provenance.sidecar_sha256` in the manifest; otherwise it stops. It refuses any `rope_type` other than `default`.
The multimodal RoPE sections reduce to plain RoPE for text, where all three position streams are equal.

Per layer, the kernels are:
- **Embedding:** int8 rows times the f16 scale per row.
- **Norms:** zero-centred RMSNorm, `x * rsqrt(mean(x^2) + eps) * (1 + w)`.
- **Gated DeltaNet layers:**
  - `in_proj_qkv` and `in_proj_z` (qlinear), then the a and b gates (dense).
  - Causal depthwise conv with SiLU, keeping a K-1 row state.
  - l2norm of q and k, with q scaled by `1/sqrt(dk)`.
  - The recurrent delta rule, with f32 state `[32][128][128]` per layer.
  - The gated RMSNorm with `silu(z)`, then `out_proj`.
- **Full attention layers:**
  - `q_proj`, split per head into query and gate.
  - q_norm and k_norm, then partial RoPE (rotate half, first 64 dims).
  - K and V into the cache.
  - Causal GQA softmax attention, times `sigmoid(gate)`, then `o_proj`.
- **MLP:** `down(silu(gate) * up)`.

The model then applies a final norm, the lm_head (4-bit qlinear) and an argmax on the device.

## Verification against PyTorch: PASS

The reference is the upstream `Qwen3_5ForCausalLM` from transformers 5.22 (torch 2.11, cu128). It is built from the
sidecar's `text_config` on the meta device, with every weight taken from the same `.ecqf`:
- **qlinear:** a float32 torch module doing signs, Hadamard, plate and on the fly dequant.
- **Embedding:** int8 rows times their scale.
- **Dense tensors:** converted to float32.

The run uses float32, TF32 off, eager attention and no hub access. HF runs its own torch fallbacks:
- **conv:** `causal_conv1d` fallback.
- **Prefill delta rule:** the chunked form.
- **Decode delta rule:** the recurrent form.

So HF and the engine compute the same model with different formulations. Before it is used, the reference's qlinear
module is checked against the phase 1 float64 spec reference on four modules (3-bit and 4-bit): max abs 1.8e-6 to
4.1e-6 (threshold 1e-4).

Prompt: the chat template (thinking off) around "Explain in two sentences why the sky is blue.", 23 tokens, then
32 greedy tokens. The engine dumped every stage for the prefill rows and for the 31 decode steps:
- **Stages:** embedding, the residual stream after every mixer and after every MLP (32 layers), the final norm and
  all logits.
- **Reference rows:** a teacher-forced HF pass over prompt plus generated tokens gives the reference row for each
  stage at every position.

Thresholds were fixed in the script before any comparison ran:

| check | threshold | result |
|---|---|---|
| every stage, prefill and decode: `max abs diff / max abs ref` | < 1e-3 | worst 2.1e-5 (layer 22 after the mixer, prefill) |
| logits, max abs diff over the reference top 10 of every row | < 1e-2 | prefill 2.8e-4, decode 2.0e-4 |
| logits, max abs diff over the whole vocabulary | < 5e-2 | prefill 7.5e-4, decode 2.1e-4 |
| argmax equal at every position | all | 23/23 prefill, 31/31 decode |
| greedy tokens equal to an independent HF greedy run with its own cache | identical | 32/32 identical |
| prefill in 5 token chunks against one 256 token chunk | same pass | bit identical (all stages, all logits) |

Context for those numbers:
- **HF noise floor:** HF's cached decode logits against its own full pass are 4.3e-5 apart, so the engine sits
  about 5 times above HF's own formulation noise.
- **Closest greedy step:** the smallest top-1 over top-2 logit margin along the generated text is 0.013, at step 27.
  The engine's logit error is 65 times smaller than that margin.
- **Chunked prefill:** the 5 token run is bit identical because every kernel orders its sums per token, so
  chunking changes nothing.

The answer, run until the chat turn ends:

> The sky appears blue because sunlight scatters off gas molecules in the atmosphere, with shorter blue wavelengths
> being deflected more strongly than longer red wavelengths. This phenomenon, known as Rayleigh scattering, causes
> blue light to spread across the sky while allowing other colors to pass through more directly to the observer.

After the kernel changes below, the phase 1 qlinear gate was run again: 24 cases, worst 5.9e-6 (threshold 1e-4),
PASS. After the last change (the `--stop` option), the binary was rebuilt and both dumps were made again. Compared
against the same reference, they gave the numbers above, unchanged.

## Speed and memory on the RTX 5080

Timing method:
- One warmup generation, then one timed run, all on the engine's stream.
- **Prompt time:** from ids on the host to the first token on the host, including the lm_head and argmax.
- **Decode tok/s:** decode steps over decode time. Every step reads its token back to the host (streaming), so the
  host sync is inside the number.
- The reference was not on the GPU during timing. The desktop held 1291 MiB of the card throughout.
- The `--stop` row comes from the final binary. The other rows come from the build just before it, which differed
  only in that command line option.

| run | prompt tokens | prompt tok/s | decode tok/s (127 steps) |
|---|---|---|---|
| chat prompt, trial 1 / 2 / 3 | 23 | 104.6 / 111.7 / 110.8 | 119.2 / 125.6 / 125.1 |
| 852 token prompt, trial 1 / 2 / 3 | 852 | 112.8 / 111.9 / 112.0 | 114.5 / 115.2 / 115.2 |
| chat prompt, CUDA Graph off | 23 | 111.1 | 104.0 |
| chat prompt, stop at the chat end token (`--stop 248046`) | 23 | 111.1 | 127.0 (59 steps) |

Memory:

| measure | MiB |
|---|---|
| engine allocations (sum of its `cudaMalloc`) | 5186 |
| of which weights (embedding int8 970, qlinear 3796, dense) | 4780 |
| of which KV cache (f32, 4096 context), DeltaNet state, activations | 406 |
| device used minus the baseline before the engine started, after load and after the run | 5192 |
| peak VRAM on the card with the desktop | 6483 of 16276 |

The engine allocates everything at load and nothing after. The device delta was the same after load and after the
run, including the CUDA Graph.

### Decode kernel changes made in this phase

Measured with Nsight Systems 2026.6.1, kernel time over forward passes, CUDA Graph off. The first working build
decoded at 55 tok/s, and the phase 1 qlinear matvec took 82% of kernel time. That build streamed the 3796 MiB of
packed weights at an effective 219 GB/s, against the card's 960 GB/s.

| change | effect |
|---|---|
| `ecq_qmv1` for one token: a warp computes 4 rows (2 for small matrices) and reuses each loaded chunk of x for all of them, instead of reloading x for every row | with the next row: 55 to 82 tok/s |
| DeltaNet gate kernel: grid of value heads by tokens instead of one block per token | 1.66 to 0.16 ms per forward |
| exact small integer to float by the `2^23` mantissa trick instead of the int to float unit (7.9 G conversions per token) | with the next row: 82 to 125 tok/s |
| RMSNorm: 1024 threads per row | 0.54 to 0.18 ms per forward |

The conversion is exact, and the phase 1 gate and the model comparison were both run again after these changes.

Kernel time is now 8.1 ms per forward, 6.6 ms of it in qlinear (before: 18.8 and 15.5). These averages include the
prefill forwards. At 125 tok/s the decode streams the weights at an effective 498 GB/s, about 52% of the card's
bandwidth, with the host sync and the small kernels counted. Most of the remaining non-matvec time is the Hadamard
rotation: 201 small launches, 0.73 ms. Modules that take the same input and seed could share one rotation.

## Departures from the plan, and what is not done

- **Prefill is not optimized.** It reuses the phase 1 matvec in 4 token tiles, so the weights are re-read for every
  4 prompt tokens. Prompt speed (112 tok/s) is therefore about decode speed, not tensor core speed. The plan puts
  tensor core prefill and the chunked DeltaNet scan in phase 3; that is where this belongs.
- **KV cache is float32**, not the plan's fp16 (256 MiB at 4096 context). This is simpler to verify; fp16 can come
  with longer contexts.
- **The embedding table is on the card** (970 MiB int8), not in host RAM as the plan says for the 27B. It fits on a
  16 GB card for the 9B.
- **No C++ tokenizer.** Prompts are tokenized by `python/tests/cuda_model_compare.py ids` (the model's own
  `tokenizer.json` and chat template) and passed with `--ids-file`. Output ids are decoded in Python.
- **Stop token.** `config.json` lists eos 248044 (`<|endoftext|>`). A chat turn ends two tokens earlier, at
  `<|im_end|>` (248046, then a newline), which `tokenizer_config.json` names only as a string.
  `generate --stop IDS` adds stop ids; the `ids` tool prints the one to pass. Without it, a chat answer runs two
  tokens past the end of the turn.
- **Not done in this step:**
  - token equality with the Metal runner;
  - wikitext-2 perplexity;
  - a sampler beyond greedy argmax;
  - `.ecpl` cartridges;
  - context length beyond 4096;
  - the 27B;
  - the comparison with the desktop off the card.

## Reproduce

All commands run from the repo root. `PY` is a Python with torch (CUDA), transformers 5.22 or newer and tokenizers.
Run the engine and the reference one after the other, never together.

```
cmd /c "native\cuda\build.bat"
PY -B python/tests/cuda_model_compare.py ids --model-dir models/qwen3.5-9b --prompt "Explain in two sentences why the sky is blue." --out ids.txt
native/cuda/build/ecq_cuda.exe generate models/qwen3.5-9b/qwen3.5-9b.ecqf --ids-file ids.txt --max-new 32 --all-logits --dump dump_c256
native/cuda/build/ecq_cuda.exe generate models/qwen3.5-9b/qwen3.5-9b.ecqf --ids-file ids.txt --max-new 32 --all-logits --chunk 5 --dump dump_c5
PY -B python/tests/cuda_model_compare.py reference --model models/qwen3.5-9b/qwen3.5-9b.ecqf --ids-file ids.txt --engine-dump dump_c256 --out ref
PY -B python/tests/cuda_model_compare.py compare --ref ref --dump dump_c256 --dump dump_c5 --report compare.json
native/cuda/build/ecq_cuda.exe generate models/qwen3.5-9b/qwen3.5-9b.ecqf --ids-file ids.txt --max-new 128 --ignore-eos --json timing.json
```
