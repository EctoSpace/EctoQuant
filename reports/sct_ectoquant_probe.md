# EctoQuant + SCT probe

Date: 2026-12-01. Machine: M4 Pro, 48 GB. Base: `models/qwen3.8-27b.ecqf` (unchanged, SHA-256 `9184a035...a6133` before and after).
Scripts: `experiments/sct_probe/`. Raw numbers: `experiments/sct_probe/results_*.json`.

## Verdict

| Test | Result |
|---|---|
| Part 0: plain truncated SVD at 2.5 bpw | **FAIL**, by far (MLP block cos 0.404, rel 0.915). The Hadamard rotation leaves the singular values unchanged (max difference 5e-6), and 90% of the energy needs rank about 3,460 of 5,120. |
| Part 1 (Test B): SCT core + 2-bit residual | **FAIL at every rank and group size.** Best 2-bit row: cos 0.891, rel 0.474. Even plain 3-bit fails (0.965). At matched bits, the core loses to spending the bits on the residual. |
| Part 2 (Test A): skill cartridge | **Skill: PASS** (0/10 to 10/10 held out, on the native runner). **Norm drift: PASS** (2e-12). **Native: PASS** (cartridge accepted, speed within noise). **Zero forgetting: FAIL** (PPL 8.015 to 9.504, +18.6%). A KL-anchored rerun reduced this to +7.3%, still not zero. |

## Shared setup (Parts 0 and 1)

- **Calibration:** 16 sequences of 128 tokens.
  - 8 sequences come from our WikiText-2 v2 slice (ids 0 to 1023); 8 are Python from `python/*.py`.
  - 12 sequences are for calibration (1,536 tokens). 4 are held out (2 wiki, 2 Python; 512 tokens), and every number below comes from those 4.
- **Memory:** the inputs to layer 12 need layers 0 to 11, so the capture loaded layers 0 to 15 and nothing deeper. Peak RSS was 6.8 GiB.
  - The probe itself dequantizes only the 12 MLP matrices of layers 12 to 15.
- **Reference:** the dequantized 4-bit `.ecqf` weight in the unrotated input space, `W_eff = Wq H S`. That code path matches the runner's `QLinear` to 4e-7. Dense BF16 is not used anywhere.
- **Gate (fixed before running):**
  - Measured on the MLP block output `down(silu(gate x) * up x)`, with all three matrices replaced.
  - Pooled over the 512 held-out tokens and taken at the worst of the 4 layers.
  - Must reach `cos >= 0.990` and `rel <= 0.14`.
  - The worst single matrix is shown as well. Dropping position 0 changes the pooled block numbers by at most 0.003 across all rows and layers, so position 0 does not dominate.
- **Quantizer:** MLX `mx.quantize` (affine round-to-nearest, f16 scale and bias per group).
  - The residual is rotated into the format's stored domain before quantizing, using the module's own Rademacher signs and a blockwise Hadamard with B=1024, then rotated back.
- **SCT core:** the rank-r `U V` that minimizes `||(W - UV) X^T||` on the calibration tokens.
  - It uses `H = X^T X + lam I`, with `lam` = 1% of the mean of `diag(X^T X)`. Damping is needed because 1,536 tokens leave H rank-deficient.
  - `gate`/`up` are solved on the input side (Cholesky of H, 5120 square).
  - `down` is solved on the output side (`W H W^T`, 5120 square), so the 17408-square H is never formed.
- **Bits per weight:** these include the factors and the group scales and biases. The figures shown are for the 17408 x 5120 shape.
- **Size projection:**
  - 27B: the current file's non-linear bytes (1.34 GB: int8 embedding, norms and the like) plus 25.6 B linear weights x bpw / 8.
  - 50B: that figure scaled by 50 / 26.9.
  - It assumes every linear layer pays the MLP-shape bpw; smaller matrices would pay more for a rank-r core.
  - For reference, the current `.ecqf` (3.98 bpw linear) is 13.12 GiB, or 24.39 GiB scaled to 50B.

## Part 0 and Part 1 results (layers 12 to 15, held out)

| Config | bpw | Block cos | Block rel | Worst matrix cos | Worst matrix rel | 27B GiB | 50B GiB | Verdict |
|---|---|---|---|---|---|---|---|---|
| **P0** plain SVD r=618, FP16, no residual | 2.50 | 0.404 | 0.915 | 0.661 | 0.750 | 8.69 | 16.16 | FAIL |
| P0 extra: activation-weighted SVD r=618, no residual | 2.50 | 0.610 | 0.794 | 0.726 | 0.688 | 8.69 | 16.16 | FAIL |
| Control: 2-bit g64, no core | 2.50 | 0.870 | 0.497 | 0.938 | 0.350 | 8.69 | 16.16 | FAIL |
| Control: 2-bit g128, no core | 2.25 | 0.857 | 0.529 | 0.932 | 0.371 | 7.95 | 14.78 | FAIL |
| Control: 3-bit g128, no core | 3.25 | 0.965 | 0.263 | 0.983 | 0.186 | 10.93 | 20.32 | FAIL |
| SCT r=64 FP16 + 2-bit g64 | 2.76 | 0.880 | 0.492 | 0.943 | 0.342 | 9.47 | 17.60 | FAIL |
| SCT r=64 FP16 + 2-bit g128 | 2.51 | 0.867 | 0.527 | 0.937 | 0.364 | 8.72 | 16.21 | FAIL |
| SCT r=64 4-bit + 2-bit g64 | 2.57 | 0.880 | 0.492 | 0.943 | 0.342 | 8.91 | 16.56 | FAIL |
| SCT r=64 4-bit + 2-bit g128 | 2.32 | 0.867 | 0.527 | 0.937 | 0.364 | 8.16 | 15.18 | FAIL |
| SCT r=128 FP16 + 2-bit g64 | 3.02 | 0.884 | 0.487 | 0.945 | 0.338 | 10.24 | 19.03 | FAIL |
| SCT r=128 FP16 + 2-bit g128 | 2.77 | 0.871 | 0.523 | 0.938 | 0.360 | 9.49 | 17.65 | FAIL |
| SCT r=128 4-bit + 2-bit g64 | 2.64 | 0.884 | 0.487 | 0.945 | 0.338 | 9.10 | 16.93 | FAIL |
| SCT r=128 4-bit + 2-bit g128 | 2.39 | 0.871 | 0.523 | 0.938 | 0.360 | 8.36 | 15.54 | FAIL |
| SCT r=256 FP16 + 2-bit g64 | 3.54 | 0.891 | 0.474 | 0.947 | 0.331 | 11.78 | 21.90 | FAIL |
| SCT r=256 FP16 + 2-bit g128 | 3.29 | 0.878 | 0.510 | 0.941 | 0.352 | 11.04 | 20.51 | FAIL |
| SCT r=256 4-bit + 2-bit g64 | 2.78 | 0.890 | 0.475 | 0.947 | 0.331 | 9.51 | 17.69 | FAIL |
| SCT r=256 4-bit + 2-bit g128 | 2.53 | 0.878 | 0.512 | 0.941 | 0.353 | 8.77 | 16.30 | FAIL |
| SCT r=128 FP16 + **3-bit** g128 (reference row) | 3.77 | 0.969 | 0.254 | 0.985 | 0.175 | 12.47 | 23.19 | FAIL |

**Spectrum check** (all 12 matrices):

| Check | Result |
|---|---|
| Max difference between singular values of the stored (rotated) and unrotated weights | 2e-6 to 5e-6 of σ_max: identical, as an orthogonal rotation requires |
| Energy captured at r=618 | 32 to 38% |
| Energy captured at r=256 | 17 to 22% |
| Rank needed for 90% / 99% of the energy | 3,388 to 3,536 / 4,806 to 4,842 (of 5,120) |

**What this says**
1. **The weights are dense, not low-rank, in either domain.** The rotation cannot change that, and plain SVD at 2.5 bpw destroys the layer.
2. **The SCT core buys only +0.01 to +0.02 cos at 2.3 to 3.5 bpw** (best: r=256 + 2-bit g64 at 0.891 against 0.870 for the plain 2-bit g64 control).
   - At about 3.3 bpw, the same bits are worth far more as a third residual bit: r=256 FP16 + 2-bit g128 (3.29 bpw) gives 0.878, against 0.965 for plain 3-bit g128 (3.25 bpw).
   - 4-bit factors match FP16 factors at lower cost, so factor precision is not the issue.
3. **Nothing at or below 3.77 bpw passes the gate**, including plain 3-bit round-to-nearest (cos 0.965).
4. **Caveats:**
   - The core was fit on only 1,536 tokens for 5,120 and 17,408 input dimensions.
   - The residual quantizer is plain round-to-nearest; error-feedback methods such as GPTQ were not tried.
   - So the conclusion holds "at this calibration size and quantizer", not for every possible core.

## Part 2 (Test A): Butterfly skill cartridge

- **Skill:** reply with exactly one JSON object `{"intent": str, "steps": [str, ...], "verdict": str}`, with no fences and no prose.
  - One strict checker is used for target filtering, OFF and ON: the whole reply must parse, have exactly those 3 keys, and have the right types.
- **Data:** 30 train prompts and 10 held-out prompts (`skill_prompts.json`), all short how-to and decision questions.
  - The targets are self-distilled: the frozen base, given the format instruction, answered all 30 in a passing format.
  - Training saw only the plain prompt (context distillation).
  - All ids come from the native tokenizer, so training and native evaluation see the same ids.
- **Training (MLX, base frozen):**
  - Trainable: only the plate angles of MLP `gate`/`up`/`down` in layers 54 to 63 (30 plates, 276,480 angles).
  - Adam with lr 3e-3, batch 5, 12 epochs, L2 1e-4.
  - The prefix (layers 0 to 53) ran once per example, and only its hidden states were kept. Peak MLX memory was 11.3 GiB.
  - Train time was 481 s; target cross-entropy went from 1.048 to 0.0028 after the int8 export, the same as before it.
- **Export:** `models/sct_skill_test.ecpl` stores int8 angles with one scale per plate.
  - It has the ECPL header, CRC-32, SHA-256, RS parity and the base fingerprint. `inspect_ecqf.py --base` passes 93/93 checks, with 0 bad RS blocks.
  - Size is 336.4 KiB, against the ~310 KiB target. Dense trained int8 barely compresses, so 10 layers lands slightly over.
- **Extra row: run 2.** One rerun with settings fixed in advance and no sweep, writing to `models/sct_skill_test_kl.ecpl`.
  - It adds `KL(base || cartridge)` (weight 1.0) on 8 anchor sequences disjoint from the PPL slice: WikiText-2 *train* split plus `python/wrap_ecqf.py`.
  - Everything else is the same as run 1. Run 1 remains the main result.
- **Rank-4 side branch:** not needed, because pure Butterfly angles reached 10/10. Not built.

| | Base only (OFF) | ON: `sct_skill_test.ecpl` (run 1) | ON: run 2, KL anchor (extra) |
|---|---|---|---|
| File size | n/a (OFF = all-zero `identity.ecpl`) | 344,521 B = **336.4 KiB** | 340,415 B = 332.4 KiB |
| Norm drift, Frobenius (float64, worst plate; at the level of rounding when summing 89M squares, since rows agree to 2e-16) | 0 | **2.0e-12** | 2.0e-12 |
| Norm drift, rows (worst) | 0 | **2.2e-16** | 2.2e-16 |
| Weight change (mean relative) | 0 | 0.222 | 0.206 |
| Held-out skill pass, native default | **0/10** | **10/10** | 10/10 |
| Held-out skill pass, native `--fast-prefill` | not run | 10/10 | not run |
| WikiText-2 PPL, 1022 tokens, default | **8.0154** | **9.5036 (+18.6%)** | 8.5988 (+7.3%) |
| WikiText-2 PPL, `--fast-prefill` | 8.0157 | 9.5042 | 8.5991 |
| Decode tok/s, default (median of 3, interleaved OFF/ON) | 13.64 | 13.36 | not rerun (same 30 plates) |
| Decode tok/s, `--fast-prefill` | 13.60 | 13.50 | not rerun |
| Checks | | Norm drift PASS, skill PASS, **forgetting FAIL**, native PASS | Forgetting FAIL (smaller) |

**Notes on the table**
- **Decode speed:** each run decoded 99 tokens (OFF) or 116 tokens (ON) from the same 64-token raw WikiText prompt. Individual runs ranged from 13.25 to 13.70 tok/s, so OFF and ON are within noise.
  - An earlier back-to-back batch (all OFF, then all ON) showed a 4% gap, but OFF alone slid from 13.50 to 12.98 tok/s within that batch, so that result was discarded as drift.
- **Native acceptance:** the native runner printed "cartridge models/sct_skill_test.ecpl: 30 plates applied".
- **"Orthogonal" is not "harmless":** norms are preserved exactly, but each plated weight moves by about 22% (relative Frobenius). That movement is where the PPL loss comes from.
- **Limits of the skill result:** 10 test prompts in the same style as training; out-of-distribution prompts were not tested. The cartridge is always on, so every chat reply becomes JSON, which is the intended skill.

### Native Metal runner outputs (default path)

**Prompt:** "How do I rename a branch in git?"

- **OFF:** "To rename a branch in Git, use the `git branch` command with the `-m` (move) flag.\n\n### Syntax\n\n```bash\ngit branch -m <old-name> <new-name>\n```..." (markdown; hit the 160-token cap)
- **ON:** `{"intent":"The user wants to know how to rename a git branch.","steps":["Open a terminal and navigate to your git repository directory.","Run the command 'git branch -m <old_branch_name> <new_branch_name>' to rename the local branch.","If you want to rename the currently checked-out branch, you can simply use 'git branch -m <new_branch_name>'."],"verdict":"Using git branch -m is the standard way to rename a local git branch."}` (100 tokens, then end of turn)

**Prompt:** "How do I boil an egg so the yolk stays soft?"

- **OFF:** "To achieve a perfectly soft, jammy yolk with a fully set white, the key is **precise timing** and **temperature control**. Here's the most reliable method:\n\n### The Best Method: ..." (markdown; hit the cap; quote trimmed, one emoji dropped and an apostrophe straightened)
- **ON:** `{"intent": "The user wants to know the specific method and timing for boiling an egg to achieve a soft, runny yolk while keeping the white fully cooked.", "steps": ["Start by bringing a pot of water to a boil.", "Carefully lower the eggs into the boiling water using a spoon to avoid cracking them.", "Boil the eggs for exactly 6 to 7 minutes.", "Immediately transfer the eggs into a bowl of ice water to stop the cooking process and make them easier to peel."], "verdict": "Boiling for 6-7 minutes and shocking in ice water is the most reliable way to get a soft yolk."}`

## Recommendation

1. **Stop Test B as specified.**
   - An SCT core plus a 2-bit round-to-nearest residual is far from the gate (best cos 0.891 against 0.990 needed).
   - The core adds almost nothing over the residual bits it costs.
   - If sub-4-bit matters, change the residual quantizer, not the core: an H-aware, error-feedback quantizer (GPTQ style) with more calibration tokens. Measure plain 3-bit GPTQ against this same gate first, since it is the cheapest candidate.
2. **Keep cartridges as the skill-delivery path, and treat forgetting as the open problem.**
   - The mechanism works: 336 KiB, verifiable, no base changes, accepted natively, with no measurable decode cost.
   - Make KL anchoring the default. In one run each (one seed), it cut the PPL increase from 18.6% to 7.3%. Run 2 also took 96 optimizer steps against 72, because the anchors were added to each epoch.
   - Next, try a larger and more diverse anchor set, fewer plated layers, and early stopping. Early stopping is worth testing, since CE was already 0.02 by epoch 6, though PPL at that point was not measured.
   - Choose settings on a general-text validation set that is not the PPL slice, and aim for PPL drift under 1%.
3. **Then test generalization:** out-of-distribution prompts, plus one non-format skill, before scaling up the cartridge work.

## Notes

- **Concurrency:** MLX and the native runner were never run at the same time.
- **Files:** the scripts are in `experiments/sct_probe/`; the two `.ecpl` files are written under `models/`, which git ignores.
