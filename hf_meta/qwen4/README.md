---
license: apache-2.0
base_model: Qwen/Qwen4-35B-A3B
base_model_relation: quantized
pipeline_tag: image-text-to-text
library_name: mlx
language:
- en
tags:
- quantized
- 4-bit
- mlx
- apple-silicon
- mixture-of-experts
- ectoquant
---

# Qwen4-35B-A3B EctoQuant

Qwen4-35B-A3B (35B parameters, 3B active, reads images) at 4.50 quantized body / 4.70 whole-file bpw (4.97 excluding
the n-gram table), as one checkable EctoQuant file for Apple silicon Macs with 48 GB of memory. Reproducibly converted
with `experiments/qwen4/convert_qwen4.py`. The runner, converter, file format and every measurement are on GitHub:
[EctoSpace/EctoQuant](https://github.com/EctoSpace/EctoQuant).

## Files and official hashes

These files are **unsigned**. Per-tensor and sidecar SHA-256 hashes detect accidental corruption and sidecar drift,
not publisher authenticity (an attacker who replaces the whole file can also recompute its internal hashes). To check
authenticity, compare the hash printed at load (or by `experiments/qwen4/mlx_qwen4.py verify`) against a trusted hash
such as the official values below:

| file | size | official hash | what it is |
|---|---|---|---|
| `qwen4-35b-a3b.ecqf` | 30.39 GiB | manifest SHA-256 `72036e216360e770dc80f857f360ab13ac907229dc27b6cade4a70cbb9482f8c`; cartridge tensor fingerprint `bcf76e18d9f1918bc53578dc9feab4a38b1cd00a65238c88c6203ff3e9ec5eef` (1,757 per-tensor SHA-256 hashes) | experts and attention at 4-bit (g64), n-gram table at 4-bit (g128), hyper-connection mixers / norms / router / embedding / output head at BF16 |
| `qwen4-35b-a3b.sidecars/vision.ecqf` | 0.8 GiB | per-tensor SHA-256 | the image encoder, full precision |
| `qwen4-35b-a3b.sidecars/mtp.ecqf` | 0.5 GiB | per-tensor SHA-256 | the checkpoint's own draft head for speed mode, 4-bit |
| `qwen4-35b-a3b.sidecars/tokenizer.json`, `chat_template.jinja`, `generation_config.json` | small | pinned inside `.ecqf` (`provenance.sidecar_sha256`), checked at every load | tokenizer, chat template and sampling defaults |
| `qwen4-35b-a3b.sidecars/config.json`, `preprocessor_config.json` | small | not pinned (the model configuration the runner uses is inside the `.ecqf` manifest) | model type for picking the runner; image preprocessing settings |

Every `.ecqf` carries SHA-256 hashes of its weights and settings; the runner refuses altered tokenizer files.

## Quick start

Needs an Apple silicon Mac with 48 GB of memory and [uv](https://docs.astral.sh/uv/):

```
git clone https://github.com/EctoSpace/EctoQuant && cd EctoQuant
uv run ectoquant doctor
uv run ectoquant start
```

`start` downloads the model if needed (about 32 GiB), checks every tensor hash once (writing a `.verified.json` cache
bound to size, mtime and header bytes), prints the hash, and opens an interactive chat. To serve it over OpenAI
(`http://127.0.0.1:11434/v1`) and Ollama (`http://127.0.0.1:11434`) APIs:

```
uv run ectoquant serve
```

Sampling defaults in `chat` and `serve` follow the model's own settings (`temperature: 1.0`, `top_p: 0.95`, `top_k: 20`;
pass `--temperature 0` or `"temperature": 0` for greedy decoding). For image questions and speed-mode benchmarks:

```
uv run --extra vision python -B experiments/qwen4/mlx_qwen4.py image --image photo.png --question "What is in this picture?"
uv run python -B experiments/qwen4/mlx_qwen4.py mtp --k 1
```

## Measured (M4 Pro, 48 GB)

### Quality (WikiText-2 test, first 32 windows of 512 tokens = 16,352 predictions, same runner)

| | original BF16 | this file | mlx-community 4-bit (default conversion) |
|---|---|---|---|
| size | 106 GiB | **30.39 GiB** | 29.95 GiB |
| perplexity (lower is better) | 7.882 | **8.166 (+3.6%)** | 9.974 (+26.5%) |
| paired diff vs community 4-bit (95% bootstrap CI) | | **-18.1% [-20.8%, -15.5%]** (`dNLL -0.200 [-0.233, -0.169]`) | baseline |
| picks the same next token as original BF16 | 100% | **84.3%** | 75.3% |

**Why the gap (reusable finding):** the comparator is a default community conversion (not a tuned baseline) that
quantizes the 242 tiny 4-stream hyper-connection modules to 4-bit. Restoring only those 242 modules to BF16 drops the
community build's perplexity from 9.974 down to **8.231** (`experiments/qwen4/results/mlxcommunity_ablation.json`).
EctoQuant keeps them at BF16.

### Speed (MLX runner, greedy)

| metric | measured |
|---|---|
| writing, plain (128 to 4,096 token prompts) | 33 to 39 tokens per second (34.3 on the MTP benchmark prompt) |
| writing, speed mode (`mtp --k 1`, **one prompt, 256 tokens**) | 41.5 tokens per second (1.21x), 80.3% of draft guesses accepted |
| first token, short prompt | 0.12 s |
| image encoding (CPU, before the answer) | about 7 to 7.5 s |
| peak MLX memory | 20.23 GiB (short chat) / 25.5 GiB (benchmark) |

The vision encoder matches the original Qwen4 code to 4e-6 relative error; all 40 text layers match the original
model's maths to bf16 float rounding.

### Cartridge experiments on Qwen4 (`experiments/revolver_proof/results/`, 10 quiz items each, greedy)

All runs below are experimental (2-stage Givens plates trained on MLX, general drift measured on 403 tokens):

| cartridge | task score (base -> cartridge) | general NLL change | outcome |
|---|---|---|---|
| `strict_style` / `strict_style_tail` | 0/10 -> **8/10** and **7/10** | -0.004 / -0.009 | narrow formatting style worked (no prompt-only control run yet) |
| `project_py` (repo knowledge) | 1/10 -> 1/10 | +0.036 | failed |
| `project_cpp` (repo knowledge) | 0/10 -> 0/10 | +0.059 | failed |
| `project_py_anchored_ep4` | 1/10 -> 1/10 | -0.006 | failed (L2 collapsed int8 scale to ~3 levels on worst plate) |
| `project_py_mid_ep4` | 1/10 -> 2/10 | +0.056 | failed |
| `project_py_deep` (4 stages, lr 5e-3) | 1/10 -> 4/10 | +0.336 (perplexity x1.40) | failed: heavy general-text damage |
| `project_py_mid` + `strict_style_tail` stacked (Shotgun) | repo 2/10, style **7/10 -> 4/10** | +0.062 | stacking interfered and hurt style |

Summary: narrow style cartridges worked on Qwen4, repository-knowledge cartridges failed, and stacking degraded the
working style cartridge.

## Known limits

- Apple silicon with 48 GB of memory only; no Intel Macs, Windows, Linux or phones; not for serving many users.
- Prompts over 8,192 tokens still run, but the runner uses dense attention rather than the model's sparse attention
  beyond 8,192 tokens and logs a warning.
- Speed mode (`mtp`) with 2 or 3 guesses per step is not faster than 1, and even at `k=1` output is not token-identical
  to plain mode (first 14 of 256 tokens match on the single benchmark prompt before a bf16 tie diverges).
- Images are encoded on the CPU (~7 s each) and are not exposed over the HTTP server. On 4 small synthetic test
  pictures, 2 answers were fully right.
- Not measured yet: real tasks (MMLU-Pro, GSM8K, HumanEval) and llama.cpp (the installed version cannot read Qwen4's
  tokenizer).

## License

Apache 2.0, the license of the base model [Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) (`LICENSE`).
