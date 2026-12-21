# Qwen4-35B-A3B in EctoQuant

Run Qwen4-35B-A3B (a mixture-of-experts model that also reads images) on a Mac with 48 GB of memory, from one
30.4 GiB file plus two small side files. Full research log and every number:
[`Qwen4-35B-EctoQuant-Research.md`](../../Qwen4-35B-EctoQuant-Research.md).

## What you need

- Apple silicon Mac with 48 GB of memory (peak use is 25.5 GiB for text, plus about 2 GiB while an image is encoded).
- Python 3.11 or newer with `mlx`, `mlx-lm`, `numpy`, `tokenizers` and `jinja2`.
- For images, also `torch`, `transformers` (5.23 or newer) and `pillow`. The image encoder runs on the CPU.
- For `ppl` and `bench`, also `datasets`.

Run one heavy job at a time.

## The files

| file | size | what it is |
|---|---|---|
| `models/qwen4-35b-a3b.ecqf` | 30.39 GiB | the text model (EctoQuant v3 container, 1,757 tensors, a SHA-256 hash for each) |
| `models/qwen4-35b-a3b.sidecars/vision.ecqf` | 855 MiB | image encoder, full precision (BF16) |
| `models/qwen4-35b-a3b.sidecars/mtp.ecqf` | 492 MiB | draft head for speed mode, 4-bit like the main file |
| `models/qwen4-35b-a3b.sidecars/` (other files) | small | tokenizer, chat template, image preprocessing settings, model config |

Model files are never stored in git. To rebuild them, see "Rebuild" below.

## Use it

For everyday use, `uv run ectoquant start` (download, hash check, chat) and `uv run ectoquant serve` (an OpenAI- and
Ollama-compatible local server) wrap this runner; see the README. The commands below call it directly.

```
python3 -B experiments/qwen4/mlx_qwen4.py verify
```
Hashes every tensor in the 30 GiB file. Expect `"bad": 0`.

```
python3 -B experiments/qwen4/mlx_qwen4.py chat --prompt "Write a haiku about the sea."
```
Streams the answer (the model thinks first, as Qwen4 does by default), then prints timings.

```
python3 -B experiments/qwen4/mlx_qwen4.py generate --prompt "The capital of France is" --max 32
```
Plain text continuation, no chat template.

```
python3 -B experiments/qwen4/mlx_qwen4.py image --image photo.png --question "What is in this picture?"
```
Encodes the picture with the vision side file, then answers (thinking off). The first picture after loading takes
longer (kernel compilation); later ones take under a second to encode and about half a second to read.

```
python3 -B experiments/qwen4/mlx_qwen4.py mtp --k 1
```
Speed mode against plain mode on the same prompt; `--k 1,2,3` tries 1 to 3 guesses per step. Writes
`results/mtp_bench.json`.

Measurement commands: `ppl --windows 32` (perplexity, KL and agreement against the stored BF16 reference),
`bench` (reading and writing speed at 128 to 4,096 prompt tokens), `image-suite` (the four test pictures, writes
`results/vision_ask.json`).

## How it works

- **Quantization** (`convert_qwen4.py`, `ecq_quant.py`):
  - Routed experts, shared expert, attention and DeltaNet projections: 4-bit affine, group 64.
  - Hashed n-gram table: 4-bit, group 128, read row by row from the memory-mapped file.
  - Everything else stays BF16: the hyper-connection mixers, norms, router, embedding and output head.
  - The quantizer tries 8 clipping ranges per group and keeps the best. That gives 11% lower weight error than
    MLX's own `mx.quantize`, and the output stays in MLX's layout, so MLX's 4-bit kernels read it as is.
- **Runner** (`mlx_qwen4.py`):
  - Follows transformers' `modeling_qwen4_moe.py`.
  - Reused from mlx-lm: the DeltaNet kernel, the expert matmul and the KV cache.
  - Written here: the 4-stream hyper-connections, the n-gram layer, gated attention with partial RoPE, M-RoPE for
    images, and the speed-mode loop.
  - Attention is dense. The model's sparse attention keeps the top 2,048 compressed key groups (8,192 tokens), so
    the two are the same up to 8,192 tokens and differ beyond.
- **Images:**
  - The encoder is transformers' own vision network with the weights from `vision.ecqf`.
  - Its features replace the image placeholder tokens.
  - Full-attention layers get 3-axis positions (time, height, width), as in transformers' `get_rope_index`.
- **Speed mode:**
  - The head reads the main model's 4 streams and the next token, then drafts k tokens.
  - The main model checks all of them in one pass.
  - On a miss, the DeltaNet, conv and n-gram states roll back to a snapshot and the accepted tokens are fed again.
  - That second pass is why more than one guess per step does not pay off yet.

## Checks

| check | result | file |
|---|---|---|
| every layer against a float32 reference built from the original weights | relative error of a layer's update 0.02% to 1%, all 40 layers | `results/check_layers.json` |
| vision encoder against transformers' `Qwen4MoeVisionModel` | relative difference 4.4e-6 | `results/vision_check.json` (`check_vision.py`) |
| quality, 32 WikiText-2 windows | perplexity 8.166 vs 7.882 original, 84.3% same next token | `results/ecqf_ecq_ppl32.json` |
| community 4-bit build, same runner | 9.974, 75.3% | `results/mlxcommunity_ppl32.json`, `results/mlxcommunity_ablation.json` |
| speed | writing 33 to 39 tok/s, reading 526 to 665 tok/s | `results/ecqf_ecq_bench.json` |
| image questions | 2 of 4 fully right | `results/vision_ask.json` |
| speed mode | 1.21x at one guess per step, 80% of guesses right | `results/mtp_bench.json` |

## Rebuild

Needs the original checkpoint (`Qwen/Qwen4-35B-A3B`, 106 GiB) in `models/qwen4-35b-a3b-hf/`:

```
python3 -B experiments/qwen4/convert_qwen4.py --out models/qwen4-35b-a3b.ecqf
python3 -B experiments/qwen4/extract_sidecars.py
```

The first takes about 5 minutes and the second under a minute on an M4 Pro. Once both are done, the original
checkpoint is no longer needed to run anything.

## License

Qwen4-35B-A3B is released by Qwen under the Apache License 2.0. Converted files keep that license and must say where
they came from.
