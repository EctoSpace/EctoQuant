---
license: apache-2.0
base_model: Qwen/Qwen3.8-27B
tags: [quantized, apple-silicon, metal, ectoquant, local]
---

# Qwen3.8-27B EctoQuant (.ecqf)

A short summary. The card published with the model on Hugging Face (EctoSpace/Qwen3.8-27B-EctoQuant) is
`hf_meta/qwen3.8/README.md`.

A 13.12 GiB single-file 4-bit build of Qwen3.8-27B (text only) for Apple silicon Macs with 24 GB or more of unified
memory, plus the native Metal runner and a trainer for small skill cartridges.

## What you get, measured on an M4 Pro (48 GB)

| | EctoQuant | llama.cpp UD-IQ4_XS | mlx-lm 4-bit |
|---|---|---|---|
| file | 13.12 GiB | 13.37 GiB | 14.09 GiB |
| decode tok/s | 13.7 (median of 9 runs, range 11.6 to 13.9; the slowest is the first, cold run) | 13.89 | 15.80 |
| decode tok/s in speed mode (`--mtp`, 215 MiB head file) | **19.2** (median, 11 prompts; output identical to plain mode) | not measured | not measured |
| memory used | 14.16 GiB (v1; v2 has the same layout) | 13.96 GiB | 15.02 GiB |
| WikiText-2 PPL (full test split, lower is better) | 8.641 | 8.494 | 8.648 |

This card describes the v2 file (`qwen3.8-27b-v2.ecqf`): same layout, size and kernels as v1 (PPL 8.830), with the
attention and DeltaNet weights re-quantized with calibration (GPTQ). Speed is unchanged (paired v2/v1 ratio 0.996).

Honest summary: at this size the IQ4_XS GGUF is still slightly better on quality (8.494 vs 8.641) and about equal on
speed in plain mode; EctoQuant ties mlx-lm 4-bit on quality with a 7% smaller file but decodes 13% slower in plain mode.
In speed mode it decodes 1.44x faster than its own plain mode with identical output (this is not a claim to be the
fastest runner: llama.cpp and MLX also support speculative decoding, which was not measured on this Mac; their plain
numbers are from 2026-12-02). What this build adds:
- **Speed mode.** `--mtp qwen3.8-27b-v2.mtp.ecqf` loads the checkpoint's own multi-token-prediction head and checks
  each guessed token with the main model in the same weight pass: 19.2 tok/s instead of 13.3, with output identical
  token for token to plain mode, and about 0.45 s to the first token either way. Plain mode stays the default.
- **Verifiable.** The file pins its tensor table, manifest, tensor bytes (2,066 per-tensor SHA-256 hashes; official
  header fingerprint `691b4352771bca060a2315f52ed036c2cb1a01f11d0d8c0d66197f1c6dfc1623`) and tokenizer files by SHA-256;
  `ectoquant start`/`chat`/`serve` check every tensor hash on first start (or any time with `python/inspect_ecqf.py --deep`),
  and the runner refuses changed tokenizer files or a mismatched cartridge at load. `sh release/verify_install.sh` checks a download end to end.
- **Deterministic.** Greedy output is identical run to run and identical to the independent MLX reference.
- **Cartridges.** Teach the model a narrow skill with a ~340 KiB `.ecpl` file trained on your Mac, with no measured
  decode slowdown on Metal (`trainer/train_cartridge.py`). Training loss stays finite (though over-rotation still
  degrades general text without a drift check), a LoRA adapter with the same guard against forgetting was more accurate
  in this comparison, and a long enough prompt beat both; see the white paper, section 6.

## Run

```
git clone https://github.com/EctoSpace/EctoQuant && cd EctoQuant && make -C native
native/build/ectoquant run --model models/qwen3.8-27b-v2.ecqf --tokenizer-dir sidecars/qwen3.8-27b --prompt "Hello" --max-tokens 128
native/build/ectoquant run --model models/qwen3.8-27b-v2.ecqf --mtp models/qwen3.8-27b-v2.mtp.ecqf --tokenizer-dir sidecars/qwen3.8-27b --prompt "Hello" --max-tokens 128
```

## Limits

Text only (the vision encoder works in the Python reference path, not yet in the native runner). One model. Measured
on one machine. Derived from Qwen3.8-27B (Apache-2.0) via the HS-OS v3 quantizer; see the white paper for method and
all measurements.
