# Repair cartridge: plan and gate (written before any run)

Date: 2026-12-02. Status: not started.

## Question

Can a ~330 KiB `.ecpl` (Butterfly angles, base frozen) pull the 3.98 bpw `.ecqf` back toward the dense model, the way
quantization-aware distillation does, but as a detachable file?

Why it matters: Steps 1 and 2 show the same-size UD-IQ4_XS GGUF dominates EctoQuant (PPL ratio x0.962 on the full
WikiText-2 split, same size, slightly faster). Quality is the axis to fix. Speed is not the claim any more.

## Gate (fixed now)

Measured with the existing full-split protocol (`ppl-full`, 289,618 predictions, paired per window against base) and the
code windows of `dsl_cartridge` (12,264 predictions).

| result | condition |
|---|---|
| PASS | full-split PPL ratio vs base <= 0.962 (matches IQ4_XS) AND code PPL ratio <= 1.000 |
| PARTIAL | ratio <= 0.980 (matches stock MLX 4-bit) AND code PPL ratio <= 1.000 |
| FAIL | anything else. A wiki gain with a code loss is domain fitting, not repair |

Base numbers: full split 8.8297, wiki subset 9.1351, code 2.4984.

## Method

- Reuse `experiments/dsl_cartridge/dsl_adapter.py`: arm `bfly`, cached prefix, layers 54 to 63, int8 export, `.ecpl`.
- Loss: KL(teacher || cartridge) on general text. No skill data.
- Training text: WikiText-2 *train* split plus one non-code, non-wiki source. Code stays untrained, so the code windows
  are a held-out domain. No test-split text anywhere.
- One run with settings fixed in advance (lr 1e-3, the lowest-forgetting bfly setting from the Step 3 sweep), one
  seed. No sweep before the first verdict.
- Control, same bytes and steps: `lora1` with the same loss. If LoRA repairs as well, the Butterfly part is not the point.

## Teacher (a large download)

| option | size | note |
|---|---|---|
| A. stock MLX 8-bit build | about 29 GiB | recommended. Fits alone in 48 GiB. Dump top-64 log-probs per position to disk once |
| B. dense BF16 | 55.6 GB | does not fit in memory on this Mac. Would need layer streaming |
| C. no teacher, plain next-token CE | 0 | weakest. Cannot separate repair from domain fitting as cleanly |

69 GiB is free on the disk, so A fits. Delete the teacher after the log-probs are dumped.

## Known limits

- Only layers 54 to 63 are adapted, so only error visible there can be repaired. If the first run shows any gain,
  the next step is more layers (prefix cache shrinks, cost grows).
- Rotations keep norms, so they cannot fix scale errors. A FAIL here says "angles alone are too weak", not "repair
  cartridges cannot work".
- Prior art to cite: QAD / QAT distillation, ButterflyQuant (learned butterfly rotations before quantizing), BOFT.

## Also queued for Step 3

`grid.py` now sweeps `lora1` at lr 3e-4 as well. In the first sweep its best lr (1e-3) was the lowest on the grid and
3e-3 diverged, so the byte-matched LoRA may be under-tuned. Rerun `grid.py` after the current run ends; it skips
finished jobs and re-picks the best lr.
