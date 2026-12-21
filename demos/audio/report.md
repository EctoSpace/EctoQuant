# CC0 piano plate on ACE-Step 1.5 turbo

`plate.safetensors` in this folder is plate v2: the epoch 25 checkpoint (400 of 1,600 steps) of a run at learning
rate 3e-3 with an L2 penalty of 2e-5 on the plate angles. It replaced plate v1 (the full 1,600 step run at 1e-2),
which sounded dull and smeared on the nocturne. The comparison, the health check and how v2 was picked are in
`out/metrics.md`. The `piano_*_plate.mp3` files here are v2 renders; base and LoRA are unchanged.

| Metric | LoRA r64 (control) | Plate v1 (full run) | Plate v2 (shipped) |
|---|---|---|---|
| Trainable parameters | 44,040,192 | 393,216 | 393,216 |
| Adapter file size | 84.05 MiB | 1.52 MiB | 1.52 MiB |
| Learning rate | 0.0001 | 0.01 | 0.003, angle L2 penalty 2e-5 |
| Optimizer steps | 1,600 | 1,600 | 400 (epoch 25 checkpoint of 1,600) |
| Training time | 1h 10m | 1h 48m | 1h 59m for the whole run |
| Time per optimizer step | 2.66 s | 4.08 s | 4.47 s |
| Peak VRAM (allocated / reserved) | 4.98 / 5.02 GiB | 4.71 / 4.75 GiB | 4.71 / 4.75 GiB |
| Final train loss (last-epoch mean) | 0.6477 | 0.6530 | not measured at the checkpoint |
| Fixed eval loss, train clips (start to end) | 1.2747 to 0.7092 | 1.2747 to 0.7158 | 1.2747 to 0.7632 |
| Fixed eval loss, holdout clips (start to end) | 1.2655 to 0.7115 | 1.2655 to 0.7227 | 1.2655 to 0.7556 |
| Plate angles (mean / max / L2 norm) | | 0.151 / 1.99 / 126.5 | 0.030 / 0.50 / 26.2 |
| Non-finite losses | 0 | 0 | 0 |

Plate v2 has a 6% higher holdout loss than the LoRA (0.7556 against 0.7115); plate v1 was 1.6% higher. v2 was not
picked for loss: later checkpoints of the same run reach a lower loss but fail the health check on the nocturne
(`out/metrics.md`).

Eval loss curve (train / holdout):

| Point | LoRA r64 (control) | Plate v1 | Plate v2 run |
|---|---|---|---|
| start | 1.2747 / 1.2655 | 1.2747 / 1.2655 | 1.2747 / 1.2655 |
| epoch 25 | 0.7286 / 0.7248 | 0.7338 / 0.7333 | **0.7632 / 0.7556** (shipped) |
| epoch 50 | 0.7140 / 0.7146 | 0.7220 / 0.7262 | 0.7523 / 0.7462 |
| epoch 75 | 0.7096 / 0.7116 | 0.7175 / 0.7238 | 0.7500 / 0.7443 |
| end | 0.7092 / 0.7115 | 0.7158 / 0.7227 | 0.7486 / 0.7430 |

Plate v1 generation check, 20 files per arm in the working folder (base, LoRA, plate):
{"hooked_linears": 192, "base_repeat_bit_identical": true, "zero_angles_bit_identical_to_base": true, "zero_angles_max_abs_diff": 0.0, "hook_calls_zero_run": 1200, "trained_differs_from_base": true, "trained_max_abs_diff": 1.2127900123596191}
