---
license: apache-2.0
base_model: ACE-Step/Ace-Step1.5
base_model_relation: adapter
pipeline_tag: text-to-audio
tags:
- ectoquant
- butterfly-plate
- cartridge
- ace-step
- music-generation
- piano
- cc0-training-data
---

# ACE-Step CC0 Piano, EctoQuant cartridge

A 1.52 MiB EctoQuant Butterfly plate that teaches ACE-Step 1.5 (turbo DiT) solo romantic piano, trained only on
CC0 recordings. It holds 393,216 rotation angles and nothing else: no scale, no new weights, no change to any ACE-Step
file. At generation time it rotates the input of 192 frozen attention linears through forward pre-hooks.

This is plate v2: an early checkpoint (400 of 1,600 steps) of a run with a lower learning rate and a small L2 penalty
on the angles. It replaced plate v1, the full 1,600 step run, which came closer to the LoRA in loss but sounded dull
and smeared on the nocturne. Both are described below.

Trigger word: `pdpianox`

## Licences

| part | licence |
|---|---|
| this repository (plate, `plate.py`, `infer.py`, card, samples) | Apache-2.0 |
| training audio: Musopen, The Complete Chopin Collection | CC0 1.0 (item-level licence on the Internet Archive) |
| base model: ACE-Step 1.5 | MIT, from its own repository; not redistributed here |

The per-file provenance of the training audio (94 files used, each with its MD5 and SHA-256, and 10 tracks left out,
each with the reason) is `demos/audio/chopin_licence_manifest.json` in the GitHub repository.

## Base model (exact)

| | |
|---|---|
| Hugging Face repo | `ACE-Step/Ace-Step1.5` |
| subfolder | `acestep-v15-turbo` |
| repo revision | `19671f406d603126926c1b7e2adc169acbcade22` |
| `model.safetensors` SHA-256 | `3f6e0797fad420a39bd33979eb6e840e30989e34a3794e843d23b60ec6e422d7` (4,787,825,604 bytes) |
| ACE-Step code commit used | `ca1e85fe9430179831e6bc6be790c332190a3866` |

The plate binds to the decoder by module name (`layers.N.self_attn.q_proj` and so on, 192 linears, all 2048 wide).
`infer.py` stops if it does not find exactly 192 matching linears.

## Use

Needs a CUDA GPU (training both arms peaked under 5 GiB of allocated VRAM; generation was not measured separately),
a clone of ACE-Step 1.5 with its own environment, and this repository. Run from this repository's folder, one line:

```
python infer.py --ace-root PATH_TO_ACE_STEP --checkpoint-dir PATH_TO_CHECKPOINTS --prompt "pdpianox, solo piano, slow and gentle nocturne, instrumental" --seed 11 --out plate.wav
```

`--checkpoint-dir` is the folder that holds `acestep-v15-turbo/`; it defaults to `checkpoints` inside the ACE-Step
clone. If the turbo model is missing there, ACE-Step's own code downloads it on first start, but it fetches the
current upstream files, not the pinned revision above, and that path was not tested for this release. To match the
samples exactly, check the SHA-256 above. Add `--no-plate` for the base model with the same prompt and seed, for an
A/B, and `--key "C minor"` to add a key. Defaults match the samples: 40 s, 8 steps,
shift 3.0, guidance 1.0.

Verified for plate v2: run from a folder holding only `infer.py`, `plate.py` and `plate.safetensors`, against a
clean ACE-Step checkout at the commit above, with `--checkpoint-dir` pointing at the pinned turbo model, this command
reproduces the stored v2 render of each of the three sample prompts at seed 11 bit for bit, and `--no-plate` reproduces
the base render of each bit for bit. The commit matters: the same command against a different ACE-Step checkout on the same
machine gave a different track, for the base model as well as the plate.

## Samples

`samples/`: three prompts, seed 11, each rendered by the base model, a LoRA control and this plate (v2). All files are
40 s, 128 kbps, 48 kHz stereo MP3, encoded with the same settings from the 24-bit WAV output, with no gain change or
loudness normalisation.

| prompt | base | LoRA r64 | plate |
|---|---|---|---|
| `pdpianox, solo piano, slow and gentle nocturne, instrumental` | `piano_nocturne_seed11_base.mp3` | `piano_nocturne_seed11_lora.mp3` | `piano_nocturne_seed11_plate.mp3` |
| `pdpianox, solo piano, fast virtuosic passage, instrumental` | `piano_virtuosic_seed11_base.mp3` | `piano_virtuosic_seed11_lora.mp3` | `piano_virtuosic_seed11_plate.mp3` |
| `pdpianox, solo piano, waltz, instrumental` | `piano_waltz_seed11_base.mp3` | `piano_waltz_seed11_lora.mp3` | `piano_waltz_seed11_plate.mp3` |

The three prompts were chosen for contrast in tempo and character, not by listening. Start with the nocturne: by ear, the
plate keeps it slow and gentle, a warm, full piano, while the LoRA turns the same prompt into upbeat jazz.
That is one listener, not blind; no formal listening test has been run.

## Training

| | |
|---|---|
| data | 64 clips of 30 to 45 s, one from each of 64 works; 8 further works held out whole for evaluation |
| captions | trigger word plus measured values only (key where it was measured reliably) |
| schedule | 100 epochs, batch 1, gradient accumulation 4, 1,600 optimizer steps, AdamW, cosine with warm-up, gradient checkpointing, seed 42 |
| plate | strides (64, 1), angles float32, initialised to zero (exact identity) |
| plate v2 (shipped) | lr 3e-3, L2 penalty 2e-5 on the angles, same 1,600 step schedule; the epoch 25 checkpoint (400 steps) is shipped |
| plate v1 (replaced) | lr 1e-2, no penalty, all 1,600 steps |
| control | standard LoRA rank 64 on the same 192 linears, lr 1e-4, same data order, timesteps and noise |
| machine | one RTX 5080 (16 GB) |

## Results

| | LoRA r64 (control) | plate v1 (replaced) | plate v2 (shipped) |
|---|---|---|---|
| trainable parameters | 44,040,192 | 393,216 | **393,216** |
| file | 84.05 MiB | 1.52 MiB | **1.52 MiB** |
| optimizer steps | 1,600 | 1,600 | 400 |
| time per optimizer step | 2.66 s | 4.08 s | 4.47 s |
| peak VRAM (allocated) | 4.98 GiB | 4.71 GiB | 4.71 GiB |
| last-epoch mean training loss | 0.6477 | 0.6530 | not measured at the checkpoint |
| eval loss, training clips, start to end | 1.2747 to 0.7092 | 1.2747 to 0.7158 | 1.2747 to 0.7632 |
| eval loss, 8 held-out works, start to end | 1.2655 to 0.7115 | 1.2655 to 0.7227 | 1.2655 to 0.7556 |
| angles, mean absolute / largest | | 0.15 / 1.99 rad | 0.030 / 0.50 rad |
| non-finite losses | 0 | 0 | 0 |
| generation, median seconds per 40 s track (base 1.8) | 2.5 | 2.5 | not timed separately |

Eval loss uses fixed noise at t = 0.2, 0.5 and 0.8. Plate v2's held-out loss is 6% higher than the LoRA's (0.7556
against 0.7115), with 112 times fewer parameters and a 55 times smaller file. Plate v1 came within 1.6%.

v2 was not picked for loss. Later checkpoints of the same run reach a lower loss (0.7430 held out at the end) but were
flagged on the nocturne by an audio health check whose tolerances and selection rule were fixed before
any v2 render. Of the 25, 50, 75 and 100 percent checkpoints of two runs (angle L2 2e-5 and 1e-4), only this one
passed on all three sample prompts. Its nocturne pass is narrow: power above 8 kHz is -34.6 dB against a flag line
near -35.1 dB, still 6 to 8 dB darker than base and LoRA there.

Correctness checks from the v1 generation run: the base model rendered twice is bit-identical; the plate at zero
angles is bit-identical to the base (1,200 hook calls per track); with the trained angles the output changes (maximum
sample difference 1.21). Plate v2 loads through the same 192 hooks, with 1,200 hook calls per track.

## Limits

- One seed, one machine, one dataset. The loss gaps between plate and LoRA are small enough that another seed could
  reorder them.
- Loss is not sound quality. No blind listening test has been run for this model; the listening notes above are
  one listener's.
- v2 was picked with three prompts and one seed, and its nocturne pass is close to the flag line.
- Forgetting outside solo piano is not measured.
- Not free at run time: the plate is an extra step before 192 linears (2.5 s against 1.8 s per track here). Folding
  `W B(theta)` into the weights at load time would remove that; not built.
- The plate is a `safetensors` file of angles, not an `.ecpl`, so it carries no fingerprint of the base model. Use
  the revision and hash above.

## Files

| file | what |
|---|---|
| `plate.safetensors` | plate v2: 192 float32 angle tensors, shape [2, 1024]; SHA-256 `df1cd0fe3e24d6b52da37b2124933a6b3a71e8055af21e0e769119de813cf174` (1,598,400 bytes) |
| `plate.py` | the plate: butterfly rotation, loader and hooks |
| `infer.py` | one-track generation with or without the plate |
| `samples/` | the nine MP3s above; the plate column is v2 |
| `results/` | from the v1 run: the A/B report, both arms' result files, the generation manifest with its checks, data provenance, and training and generation logs with local paths replaced by placeholders. The v2 figures are in the tables above |
| `LICENSE` | Apache-2.0, for this repository's files (ACE-Step 1.5 keeps its own MIT licence) |

Made with EctoQuant: https://github.com/EctoSpace/EctoQuant
