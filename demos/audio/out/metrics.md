# Piano plate v2: seed 11 side by side

All renders: ACE-Step 1.5 turbo, seed 11, 40 s, 8 steps, shift 3.0, guidance 1.0, MP3 128 kb/s.
Prompts: nocturne (p7), virtuosic (p8), waltz (p9). Metrics from `experiments/audio_cartridge/audio_health.py`
on the 24 bit wav renders, judged against the base and LoRA render of the same prompt and seed.

## Plates

| plate | lr | theta L2 | steps | holdout loss | angle norm | max angle |
|---|---|---|---|---|---|---|
| v1 (no longer in the repository) | 1e-2 | none | 1600 | 0.7227 | 126.5 | 1.99 |
| v2 (demos/audio/plate.safetensors) | 3e-3 | 2e-5 | 400 (25% checkpoint) | 0.7556 | 26.2 | 0.50 |

Both plates rotate the same 192 decoder attention linears as the LoRA control (q, k, v, o in self and cross
attention, all 2048 wide) and were trained on the same 64 clips. No input, output or vocoder facing layer is touched.

## Metrics

onset: attack sharpness, higher is crisper. hf8k: share of power above 8 kHz in dB. d_lora: long term
log mel distance to the LoRA render in dB, lower is closer. Peak is -1.00 dBFS and clipping 0 for every file
(ACE-Step peak normalizes its output).

| prompt | arm | onset | hf8k dB | flatness | d_base dB | d_lora dB | verdict |
|---|---|---|---|---|---|---|---|
| nocturne | base | 2.57 | -26.5 | 0.0001 | 0.00 | 4.35 | OK |
| nocturne | lora | 4.40 | -28.6 | 0.0007 | 4.35 | 0.00 | OK |
| nocturne | plate v1 | 2.23 | -40.7 | 0.0007 | 6.74 | 5.03 | SMEARED |
| nocturne | plate v2 | 3.33 | -34.6 | 0.0004 | 4.34 | 2.83 | OK |
| virtuosic | base | 9.11 | -23.0 | 0.0010 | 0.00 | 2.22 | OK |
| virtuosic | lora | 7.23 | -23.9 | 0.0044 | 2.22 | 0.00 | OK |
| virtuosic | plate v1 | 5.01 | -26.5 | 0.0027 | 3.93 | 2.20 | OK |
| virtuosic | plate v2 | 7.01 | -23.3 | 0.0023 | 2.19 | 1.72 | OK |
| waltz | base | 8.04 | -22.6 | 0.0008 | 0.00 | 2.68 | OK |
| waltz | lora | 6.87 | -24.7 | 0.0034 | 2.68 | 0.00 | OK |
| waltz | plate v1 | 4.63 | -22.7 | 0.0023 | 2.69 | 1.40 | OK |
| waltz | plate v2 | 5.43 | -23.7 | 0.0023 | 2.23 | 1.82 | OK |

Mean distance to LoRA over the three prompts: plate v2 2.12 dB, plate v1 2.87 dB. The clearest gain is the
virtuosic attack: onset 5.01 for v1, 7.01 for v2, 7.23 for LoRA. On the waltz v1 stays closer to LoRA in
spectrum (1.40 against 1.82 dB), though its attack is softer.

The check only partly reproduces the complaint on these three prompts: it flags v1 on the nocturne, while the
softer v1 attacks on virtuosic and waltz stay inside the tolerance. The 10 prompt validation below is the
stronger evidence.

## How v2 was chosen

The health check was rebuilt once while looking at the v1 renders: the first version used absolute ranges, passed
the plate and flagged a base render, so it was replaced by tolerances paired per prompt (the p90 of the base to LoRA
difference over 20 renders) plus the power above 8 kHz. Those tolerances were frozen before any v2 render.

The selection rule was also fixed before any v2 render: no SMEARED, NOISY or CLIPPED flag on the three demo prompts,
then the lowest mean distance to LoRA, then the higher onset sharpness. Candidates were the 25, 50, 75 and 100 percent
checkpoints of two runs (theta L2 2e-5 and 1e-4). Only the 25 percent checkpoint of the 2e-5 run passed all three;
every other candidate was flagged on the nocturne. Its nocturne pass is narrow: -34.6 dB above 8 kHz against a
flag line near -35.1 dB, still 6 to 8 dB darker than base and LoRA there.

## Validation on all 10 prompts, seed 11

Run after the pick, as a check on it. Flagged lists the prompts where a render is SMEARED. Every flag on this set
is `hf8k_db low` (dull treble); only v1 at full strength also loses attack (p1, p10). Means are over the 10 prompts.

| arm | OK of 10 | flagged | onset | hf8k dB | d_base dB | d_lora dB |
|---|---|---|---|---|---|---|
| base | | | 5.16 | -24.7 | 0.00 | 3.05 |
| lora | | | 5.33 | -27.2 | 3.05 | 0.00 |
| v1 strength 1.0 | 3 | p1 p2 p4 p5 p6 p7 p10 | 3.26 | -35.4 | 5.68 | 3.76 |
| v1 strength 0.75 | 5 | p1 p2 p4 p5 p7 | 4.60 | | | 2.75 |
| v1 strength 0.5 | 8 | p4 p7 | 5.10 | -28.7 | 2.61 | 2.67 |
| v2 (2e-5, 25%) | 10 | none | 4.61 | -27.7 | 2.83 | 1.90 |
| 2e-5, 50% | 9 | p7 | 4.74 | | | 2.09 |
| 2e-5, 75% | 9 | p7 | 4.52 | | | 2.15 |
| 2e-5, 100% | 9 | p7 | 4.54 | | | 2.13 |
| 1e-4, 25% | 9 | p7 | 4.81 | | | 2.39 |
| 1e-4, 50% | 9 | p7 | 4.96 | | | 2.51 |
| 1e-4, 75% | 7 | p2 p4 p7 | 4.71 | | | 2.68 |
| 1e-4, 100% | 7 | p2 p4 p7 | 4.79 | | | 2.66 |

The wider set agrees with the pick: v2 is the only candidate with no flag and has the lowest mean distance to LoRA.

## Findings

* Over-rotation is part of it: v1 at half strength clears most prompts, but its tone still drifts dark on p4 and p7.
* Dataset tone: the training clips are far darker than base output (median power above 8 kHz about -59 dB, versus
  -23 to -26 dB for base). Longer training pulls a plate toward that dull tone, which is what the check flags.
* Gentler training helps: v2's mean angle is 5 times smaller than v1's (0.030 against 0.151). The lower learning
  rate and the L2 penalty both contribute; the clean L2 evidence is the two v2 runs against each other (angle
  norm 28.9 at 2e-5 and 16.7 at 1e-4, same learning rate).
* Peak level gives no signal: ACE-Step caps every render, base included, at full scale before normalizing to
  -1 dBFS, so clipping cannot be measured from the output.
* All metrics are on one seed and are a proxy for what you hear. A listening check decides.

## Files

The renders in this folder stay local and are gitignored, to keep the repository light. v2 is shipped: its plate is
`demos/audio/plate.safetensors` and its three renders are the `demos/audio/piano_*_plate.mp3` files. Regenerate
the rest with `experiments/audio_cartridge/sweep_plate.py` and encode them to MP3 at 128 kb/s.

* `piano_<prompt>_seed11_{base,lora,plate_v1,plate_v2}.mp3`: the side by side set.
* `sweep_v1/`: v1 at strengths 0.15, 0.30, 0.50, 0.75, 1.00 and its 25, 50, 75 percent checkpoints.
* `plate_v2.safetensors` (1.5 MB): the chosen plate, byte for byte the shipped `demos/audio/plate.safetensors`.
