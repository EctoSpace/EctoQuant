---
license: apache-2.0
base_model: Qwen/Qwen3.8-27B
base_model_relation: quantized
pipeline_tag: text-generation
language:
- en
tags:
- quantized
- 4-bit
- metal
- apple-silicon
- ectoquant
---

# Qwen3.8-27B EctoQuant

Qwen3.8-27B at 3.98 quantized body / 4.19 whole-file bpw, as one checkable EctoQuant file for Apple silicon Macs with
24 GB of memory or more. Before rounding, each block of weights is rotated (random signs + blockwise Hadamard + a
2-stage Givens plate at angle zero) so no single value sticks out; the native Metal runner rotates the small input
vector instead of the weights. The runner, the file format and every measurement are on GitHub:
[EctoSpace/EctoQuant](https://github.com/EctoSpace/EctoQuant).

## Files and official hashes

These files are **unsigned**. Per-tensor and sidecar SHA-256 hashes detect accidental corruption and sidecar drift,
not publisher authenticity (an attacker who replaces the whole file can also recompute its internal hashes). To check
authenticity, compare the fingerprint printed at load (or by `inspect_ecqf.py --deep`) against a trusted hash such as
the official value below:

| file | size | official hash | what it is |
|---|---|---|---|
| `qwen3.8-27b-v2.ecqf` | 13.12 GiB | header fingerprint `691b4352771bca060a2315f52ed036c2cb1a01f11d0d8c0d66197f1c6dfc1623` (2,066 per-tensor SHA-256 hashes; `21,014` checks in `--deep`) | the model, attention and DeltaNet weights quantized with GPTQ |
| `qwen3.8-27b-v2.mtp.ecqf` | 215 MiB | bound to `691b4352771bca06...` | optional speed-mode head (the checkpoint's own draft layer) |
| `identity.ecpl` | 10.6 KiB | bound to `691b4352771bca06...` | an all-zero cartridge: loading it changes nothing, so it tests cartridge loading |
| `sidecars/qwen3.8-27b/` | 12.2 MiB | pinned inside `.ecqf` (`provenance.sidecar_sha256`) | tokenizer, configuration and chat template |

The model file pins the SHA-256 of every tokenizer file and every tensor; every runner refuses a modified or mismatched
tokenizer sidecar.
Note on manifest metadata: `provenance.hf_revision` is `null`, and the manifest's `"architecture"` text label still
mentions `"Cross-Layer Shared Rotated Dictionary"` from an earlier experiment even though the shared dictionary was
rejected (`group_map.G = 1`). The MLP converter (`HS-OS v3`) is the author's unreleased code, so this file can be
checked and run from the GitHub repo, but not rebuilt from scratch from it.

## Quick start

```
git clone https://github.com/EctoSpace/EctoQuant && cd EctoQuant
uvx --from huggingface_hub hf download EctoSpace/Qwen3.8-27B-EctoQuant --local-dir models
make -C native
uv run python -B python/inspect_ecqf.py models/qwen3.8-27b-v2.ecqf --deep
uv run ectoquant chat --model models/qwen3.8-27b-v2.ecqf
```

Or serve it to OpenAI/Ollama clients (`uv run ectoquant serve --model models/qwen3.8-27b-v2.ecqf`), or run the C CLI
directly with bitwise-identical speed mode (`--mtp`):

```
native/build/ectoquant run --model models/qwen3.8-27b-v2.ecqf --mtp models/qwen3.8-27b-v2.mtp.ecqf --tokenizer-dir sidecars/qwen3.8-27b --prompt "Write a Python function is_prime(n)." --max-tokens 256
```

Needs Xcode command-line tools (`xcode-select --install`) and [uv](https://docs.astral.sh/uv/).

## Measured (M4 Pro, 48 GB)

### Fair baseline comparison (full WikiText-2 test split, 567 windows)

| | this file (`v2`) | llama.cpp UD-IQ4_XS | llama.cpp UD-Q4_K_XL | MLX 4-bit |
|---|---|---|---|---|
| file size | 13.12 GiB | 13.37 GiB | 16.45 GiB | 14.09 GiB |
| WikiText-2 perplexity, full test split (lower is better) | 8.641 | 8.494 | 8.407 | 8.648 |
| decode speed, plain mode, tokens per second | 13.3 to 13.9 | 13.89 | 12.52 | 15.80 |
| decode speed with `--mtp`, tokens per second | **19.2** | (not measured) | (not measured) | (not measured) |

Calibration note: GPTQ calibration used WikiText-2 train (plus Python source) while perplexity is scored on WikiText-2
test, which favours EctoQuant on WikiText relative to GGUF files calibrated on other corpora.

Speed mode (`--mtp`) is a 1.44x to 1.50x speed-up over EctoQuant's own plain mode with output **bitwise identical** to
plain mode (85% to 89% draft acceptance across 24 prompts, first-token time 0.45 s). It is not a claim to be the
fastest runner: llama.cpp and MLX (`MTPLX`) also support draft-head decoding, which was not measured on this Mac. The
llama.cpp and MLX plain numbers were measured on 2026-12-02.

### Real tasks and long prompts (greedy, reasoning off, **no baseline runner on the same items**)

| suite | items | this file (`v2`, 95% CI) | notes |
|---|---|---|---|
| HumanEval | 164 | **93.9%** [90.2, 97.6] pass@1 | sandboxed tests; 97.9% MTP draft acceptance (20.3 tok/s) |
| GSM8K | 200 subset | **87.5%** [82.5, 92.0] | 512-token cap (20 of 25 misses hit cap; 172/177 finished right); 95.9% MTP acceptance |
| Global-MMLU (5 languages) | 750 | **73.6%** | de 72.7, es 77.3, zh 72.7, ja 72.7, ar 72.7 |
| MMLU-Pro | 1,000 subset | **61.7%** [58.7, 64.7] | answer letter only, reasoning off |
| Passkey retrieval (4k / 8k / 16k) | 15 | **15/15** | **Slow prefill:** 63 s to first token at 4k (64 tok/s), **169 s at 8k** (48 tok/s), **564 s at 16k** (29 tok/s) |

Because no baseline runner (BF16 or GGUF) was run on those real-task items, these numbers show task capability, not
quantization loss relative to full precision.

## Known limits

- Apple silicon only (M1 or newer, 24 GB or more); no Intel Macs, Windows, Linux or phones.
- In plain mode MLX 4-bit decodes faster; llama.cpp's same-size `IQ4_XS` file has slightly better perplexity.
- **Long prompts are slow:** 64 / 48 / 29 tok/s prefill at 4k / 8k / 16k tokens (63 s / 169 s / 564 s to first token;
  llama.cpp Q4_K_XL is 100+ tok/s on the same Mac). `ectoquant chat`/`serve` defaults to an 8,192-token context on
  Macs under 36 GB and warns before long prefills.
- Text only in the native runner.
- Cartridges are content-hash bound to this exact file (`691b4352771bca06...`). Published Toyl cartridge results were
  measured on an earlier internal file with the same layout; with the same KL guard against forgetting, rank-1 LoRA
  learned more and forgot less, and putting the manual in the prompt beat every adapter.

## License

Apache 2.0, the license of the base model [Qwen/Qwen3.8-27B](https://huggingface.co/Qwen/Qwen3.8-27B) (`LICENSE`).
