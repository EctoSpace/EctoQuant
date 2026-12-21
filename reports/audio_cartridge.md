# Audio cartridge: results and discoveries

Date: 2026-12-06. One machine (RTX 5080, 16 GB), one seed, one private dataset. Every number below is in
`experiments/audio_cartridge/results/summary.json`, which `experiments/audio_cartridge/export_results.py` writes from
the private run folders. The clips, captions, trained adapters and generated tracks are not in this repository.

## In one paragraph

The same Butterfly plate that adapts the EctoQuant language model (spec section 6: angles only, pure rotation) was put
in front of the attention linears of an audio diffusion model, ACE-Step 1.5 (turbo, 2B parameter DiT), and trained on
64 clips of house music against a standard rank-64 LoRA on exactly the same clips, captions, steps and random draws.
The plate reached nearly the same loss (1.2% higher on the training clips, 2.0% higher on two held-out clips) with 112
times fewer trainable parameters and a 55 times smaller file (1.52 MiB against 84.05 MiB). It needed a learning rate
100 times higher than LoRA, trained about 1.3 to 1.7 times slower per step, and is not free at generation time in this
model. In a first listening test (one listener, not blind) the cartridge tracks sounded better than the LoRA tracks:
more balanced across lows, mids and highs, where the LoRA sounded overpowered. The measured spectrum agrees in
direction: the LoRA puts more energy into the mids and is brighter than the cartridge. On bass and mids the cartridge
is also closer to the training clips, though on brightness the LoRA is (both are darker than the clips). So the lower
loss did not sound better.

## Setup

| | |
|---|---|
| model | ACE-Step 1.5 turbo DiT, about 2B parameters, bf16, frozen |
| adapted layers | 192 linears: q, k, v, o of self- and cross-attention in all 24 decoder layers (the layers ACE-Step's own LoRA targets), all 2048 wide |
| data | 64 training clips of 30 to 45 s (15 with a key in the caption), plus 2 held-out clips of the same style |
| schedule | 100 epochs, batch 1, gradient accumulation 4, 1,600 optimizer steps, AdamW (weight decay 0.01), cosine with 100 warm-up steps, gradient clip 1.0, CFG dropout 0.15, gradient checkpointing |
| LoRA control | rank 64, alpha 128, dropout 0.1, lr 1e-4 (ACE-Step's default), stock `inject_lora_into_dit`, trained in bf16 |
| cartridge | plate with strides (64, 1), angles in float32 initialised to zero, no dropout, lr 1e-2 (from the probe below) |
| fairness | both arms load the same data order, timesteps and noise, checked: the logged random draws are identical between the arms |
| eval loss | fixed noise for every clip at t = 0.2, 0.5 and 0.8, no CFG dropout, over all 64 training clips and the 2 held-out clips |

The plate rotates the input of each frozen linear, `y = W B(theta) x + b`, through a forward pre-hook. At zero angles it
is exactly the identity, so before training both arms start from the base model.

## Results

| | LoRA r64 (control) | Butterfly cartridge |
|---|---|---|
| trainable parameters | 44,040,192 | **393,216** |
| adapter file | 84.05 MiB | **1.52 MiB** |
| learning rate | 1e-4 | 1e-2 |
| training time, 1,600 steps | 88 min (3.30 s/step) | 113 min (4.24 s/step) |
| peak VRAM (allocated) | 4.96 GiB | **4.68 GiB** |
| last-epoch mean training loss | **0.7071** | 0.7161 |
| eval loss, 64 training clips, start to end | 1.3682 to **0.7499** | 1.3682 to 0.7587 |
| eval loss, 2 held-out clips, start to end | 1.4241 to **0.8103** | 1.4241 to 0.8264 |
| non-finite losses | 0 | 0 |
| generation, median seconds per 40 s track (base: 1.8) | 2.4 | 2.5 |

Eval loss during training (training clips / held-out clips):

| epoch | LoRA r64 | cartridge |
|---|---|---|
| 0 | 1.3682 / 1.4241 | 1.3682 / 1.4241 |
| 25 | 0.7726 / 0.8231 | 0.7803 / 0.8391 |
| 50 | 0.7553 / 0.8136 | 0.7659 / 0.8298 |
| 75 | 0.7504 / 0.8108 | 0.7606 / 0.8277 |
| 100 | 0.7499 / 0.8103 | 0.7587 / 0.8264 |

### Listening test

Thirty tracks were generated: 5 house prompts, seeds 11 and 22, in base, LoRA and cartridge versions, 40 s each,
8 steps, with the same seed for each prompt in every arm.

**Verdict: the cartridge sounded better.** The project author listened to the LoRA and cartridge tracks and preferred
the cartridge. It sounded more balanced across lows, mids and highs, and in the instruments it used. The LoRA sounded
overpowered, too strong in the high end. This is one listener, and the file names showed which arm each track came
from, so it was not blind. It also runs against the loss: the LoRA has the lower loss on every measure above.

**Measured spectral balance.** `spectral_balance.py` measures every track. The metric was fixed before looking at any
result:

- energy share in three bands: below 250 Hz, 250 Hz to 4 kHz, and above 4 kHz;
- power-weighted spectral centroid;
- level: RMS, peak, and the share of samples at or above 0.99 of full scale.

Spectra are Welch estimates per channel, summed. Numbers are in
`experiments/audio_cartridge/results/spectral_balance.json`.

Median over the 10 tracks per arm. The training clips are the target style, but they did not pass through the model's
audio decoder.

| | base | LoRA r64 | cartridge | training clips (64) |
|---|---|---|---|---|
| energy below 250 Hz | 86.8% | 67.5% | 78.2% | 73.5% |
| energy 250 Hz to 4 kHz | 9.3% | 30.9% | 19.0% | 19.8% |
| energy above 4 kHz | 2.4% | 2.6% | 2.1% | 5.9% |
| spectral centroid | 362 Hz | 485 Hz | 432 Hz | 681 Hz |
| RMS level | -16.0 dBFS | -17.3 dBFS | -16.6 dBFS | -15.8 dBFS |
| peak level | -1.0 dBFS | -1.0 dBFS | -1.0 dBFS | -3.2 dBFS |

Paired comparison of LoRA minus cartridge, on the same prompt and seed (median, with the number of the 10 pairs that
share its sign):

| | LoRA minus cartridge | pairs agreeing |
|---|---|---|
| 250 Hz to 4 kHz | +4.7 points | 7 of 10 |
| below 250 Hz | -4.9 points | 7 of 10 |
| above 4 kHz | +0.7 points | 8 of 10 |
| centroid | +94 Hz | 8 of 10 |
| RMS | -0.6 dB | 8 of 10 |

What the measurement says:

- **The LoRA overshoots the mids.** Training moved both arms away from the base model's heavy bass, toward the
  training clips. The LoRA went past them: its median mid share is 31%, against 20% in the clips. The cartridge
  stopped at about the clips' balance: 19% mids and 78% bass, against 20% and 74%. Those are medians per arm. Track by
  track, the gap is smaller: the LoRA has +4.7 points more mids than the cartridge (median of pairs), in 7 of 10
  pairs. The comparison with the clips was not part of the metric fixed in advance, and it holds only for bass and
  mids. On centroid and highs, the LoRA (485 Hz, 2.6%) is closer to the clips (681 Hz, 5.9%) than the cartridge
  (432 Hz, 2.1%).
- **The LoRA is the brighter of the two.** Its centroid is higher and it has more energy above 4 kHz in 8 of 10
  pairs. That matches "too strong in the high end" in direction. The biggest gap, though, is 250 Hz to 4 kHz, which
  includes the upper mids that ears often hear as harsh.
- **Above 4 kHz, every generated track has well under the clips' share.** This includes the base model, so it is
  probably the decoder. The LoRA is brighter than the cartridge, not brighter than the target style.
- **Loudness is not the cause.** Every generated file peaks at exactly -1.0 dBFS, so the generation pipeline
  normalises peaks (`generate_ab.py` writes the decoder output unchanged). No sample is near clipping, and the
  LoRA's RMS is 0.6 dB lower than the cartridge's, not higher. "Overpowered" here is tonal balance, not volume.

Caveat: this compares these two trained settings, not the two methods. The settings are LoRA rank 64 at full
strength with ACE-Step's default rate, and the cartridge at the rate its probe picked. A smaller LoRA, a lower rate or a
lower LoRA scale might not overshoot. With 10 pairs, 7 of 10 is a tendency, not a settled result.

### Learning-rate probe (96 steps each)

Run before the full training, on the same data, to pick the cartridge's rate. Rule fixed in advance: the lowest
held-out loss wins. The probe's training-clip eval uses the first 16 clips, so only its held-out column compares with
the full runs.

| arm | lr | held-out eval loss after 96 steps | s/step |
|---|---|---|---|
| cartridge | 1e-3 | 1.0704 | 4.33 |
| cartridge | 3e-3 | 0.9619 | 4.34 |
| cartridge | **1e-2** | **0.8808** | 4.32 |
| LoRA r64 | 1e-4 | 0.8804 | 2.55 |

3e-2 was not tried, and the cartridge was still improving at 1e-2, so its best rate may be higher.

## Correctness checks

- **Unit test** (`test_plate.py`): 26 of 26 checks pass on CPU and CUDA. Vector length is kept (relative error
  8.7e-8), zero angles give a bit-identical output in float32 and bf16, the plate matches an independently built dense
  rotation matrix (error 4.8e-7 at width 2048) that is orthogonal, and on a real linear layer the hook computes
  `W(Bx) + b`, sends a float32 gradient to the angles, saves and loads exactly, and restores the base output when removed.
- **Smoke test, 20 steps per arm:** finite and falling loss, every trainable tensor changed (384 of 384 LoRA tensors, 192
  of 192 plates), peak VRAM under 5 GiB, both arms start from the identical eval loss.
- **The plate is live when generating:** the base model run twice gives identical audio; with the cartridge hooked
  at zero angles the audio is still bit-identical to the base (maximum difference 0.0, 1,200 hook calls in one track);
  with the trained angles the audio changes (maximum sample difference 1.24). LoRA loads through ACE-Step's own loader.
- **The model checkpoint was never written:** the generator lists the checkpoint folder before and after and stops if
  anything changed.

## Discoveries

1. **A rotation is enough to fit a music style.** 393,216 angles, with no scale and no change to any weight's
   magnitude, removed 44.5% of the training-clip loss, against 45.2% for a LoRA with 112 times the parameters. On
   held-out clips: 42.0% against 43.1%.
2. **The cartridge needs a much larger learning rate.** 1e-2, 100 times LoRA's; at 1e-3 it was far behind after 96
   steps (held-out 1.070 against 0.880). Rotation angles are measured in radians and stay small, so a rate that suits
   weight matrices barely moves them. In the language-model study (paper, section 6) 1e-2 made the cartridge forget
   heavily, so the high rate needs its own forgetting check here (see Open).
3. **Most of the learning happens early.** Both arms had removed about 96% of their final eval-loss drop by epoch 25
   (400 steps). A run a quarter as long might sound almost the same, which a listening test can decide.
4. **The gap to held-out clips is the same for both.** Training-to-held-out difference at the end: 0.060 for LoRA,
   0.068 for the cartridge. Neither memorised the training clips more than the other on this measure.
5. **It is not free at run time in this model.** The language-model runner folds the plate into a rotation it already
   performs, so there it costs nothing. ACE-Step's weights are not rotated, so here the plate is an extra step before
   192 linears: generation took 2.5 s per track against 1.8 s for the base (+39%), about the same as an unmerged LoRA
   (2.4 s, +33%). Both could be folded into the weights at load time (`W B(theta)` for the plate, `W + BA` for LoRA)
   to remove that cost; not built.
6. **Slower to train per step, slightly lighter on memory.** 4.24 against 3.30 s/step in the full runs, and 4.32
   against 2.55 in the probe (LoRA's full-run time is probably inflated: its first two evals took twice as long as
   later ones, so the real ratio is likely between 1.3 and 1.7). Peak VRAM 4.68 against 4.96 GiB. Both fit a 16 GB
   card with room to spare.
7. **Angles grew large.** Mean absolute angle 0.14 rad, maximum 1.67 rad (about 96 degrees), so this is not a small
   perturbation of the base model.
8. **Lower loss did not sound better.** The LoRA won on every loss measure, yet the listener preferred the
   cartridge. The spectrum hints at why: with 112 times the parameters and full strength, the LoRA pushed the share
   of mids past the training clips (31% against 20%), while the rotation-only cartridge stayed at about their bass
   and mid balance. It does not explain everything: the cartridge is the darker of the two, further from the clips'
   brightness. One hypothesis, not yet
   tested: a pure rotation cannot scale any direction up, which may make it harder to overshoot. For audio, the
   diffusion loss is not a stand-in for how it sounds.

## What this does not show, and what is open

- **Sound quality.** One listener preferred the cartridge, without blinding, and the spectrum agrees in direction.
  Next: a blind test with shuffled file names and more than one listener, plus a lower-scale or lower-rank LoRA to see
  whether the overshoot is LoRA itself or just this setting.
- **Forgetting.** Nothing measures how the cartridge or the LoRA change music outside this style. The two held-out
  clips are the same style. Next: generate a set of non-house prompts with base, LoRA and cartridge and compare.
- **A same-size LoRA.** The control has 112 times the parameters. The language-model study's main result came from
  comparing a cartridge with a LoRA of about the same size (where LoRA won with a forgetting guard). Rank 1 on these
  192 layers has 688,128 parameters, 1.75 times the cartridge, and is the closest matching control.
- **Equal tuning.** The cartridge's rate was picked from three values; LoRA used ACE-Step's default untuned.
- **Seeds.** One seed per arm; the loss gaps above are small enough that another seed could reorder them.
- **Binding.** The audio plate is saved as `plate.safetensors`, not as an `.ecpl`, so it carries no fingerprint of the
  model it was trained for. Spec section 6 binding would need an ACE-Step fingerprint first.
- **Basis.** The plate works in the raw input basis of the bf16 linears, not after a Hadamard rotation as in the
  `.ecqf` runner.

## Follow-up: the CC0 piano plate

Everything above is the house music run. The demo plate in `demos/audio/` was trained later on CC0 Chopin piano with
the same setup. Its first version (v1, 1,600 steps at 1e-2) came within 2% of the LoRA's held-out loss but sounded
dull and smeared; the shipped plate v2 is the 400 step checkpoint of a gentler run (3e-3, L2 penalty 2e-5 on the
angles), 6% above the LoRA's held-out loss. Numbers in `demos/audio/report.md`, the health check and how v2 was picked
in `demos/audio/out/metrics.md`.

## Reproduce

All commands are one line, run from the private working folder (the dataset loader only reads files under the current
directory). `ACE` is a clean ACE-Step 1.5 checkout, `CKPT` its checkpoints folder.

```
python experiments/audio_cartridge/test_plate.py --json experiments/audio_cartridge/results/test_plate.json
python train_ab.py --ace-root ACE --checkpoint-dir CKPT --dataset-dir tensors --eval-dir holdout_tensors --output-dir runs/lora --arm lora --lr 1e-4 --epochs 100 --seed 42
python train_ab.py --ace-root ACE --checkpoint-dir CKPT --dataset-dir tensors --eval-dir holdout_tensors --output-dir runs/cartridge --arm cartridge --lr 1e-2 --epochs 100 --seed 42
python generate_ab.py --ace-root ACE --checkpoint-dir CKPT --out-dir generated --prompts-json prompts.json --arm cartridge --adapter runs/cartridge/final/plate.safetensors
python report_ab.py --lora runs/lora --cartridge runs/cartridge --generated generated --out report.md
python export_results.py --work-dir PRIVATE_FOLDER --probe-eval-train-n 16
python spectral_balance.py --generated generated --reference clips --out-private spectral_balance_private.json --out REPO/experiments/audio_cartridge/results/spectral_balance.json
```

(`train_ab.py`, `generate_ab.py`, `report_ab.py`, `export_results.py` and `spectral_balance.py` live in `experiments/audio_cartridge/`; give
their full path.) See `experiments/audio_cartridge/README.md` for the data preparation scripts.
