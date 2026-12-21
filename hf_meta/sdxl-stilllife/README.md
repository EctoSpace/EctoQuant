---
license: openrail++
base_model: stabilityai/stable-diffusion-xl-base-1.0
base_model_relation: adapter
pipeline_tag: text-to-image
tags:
- ectoquant
- butterfly-plate
- cartridge
- stable-diffusion-xl
- still-life
- cc0-training-data
---

# SDXL Still Life, EctoQuant plate

A 3.06 MiB EctoQuant Butterfly plate for Stable Diffusion XL base 1.0, trained only on public-domain (CC0) still-life
paintings from the National Gallery of Art. It does the same job as a LoRA trained on identical data, steps and seed,
with about 30 times fewer trainable parameters and a file 29 times smaller.

The plate is a rotation-only Givens butterfly in front of every attention projection of the UNet (`to_q`, `to_k`,
`to_v`, `to_out.0`; 560 linears). Only the angles were trained; the base weights are frozen and
unchanged. Zero angles are an exact identity.

Trigger word: `pdstillx`

## Licences

| part | licence |
|---|---|
| the plate and its manifest and results | CreativeML Open RAIL++-M (`LICENSE.md`, the SDXL licence, copied unchanged) |
| sample images in `compare/` | outputs of SDXL: see below |
| training images: National Gallery of Art Open Access | CC0 1.0 |
| base model: `stabilityai/stable-diffusion-xl-base-1.0` | CreativeML OpenRAIL++-M; not redistributed here |
| VAE used for training and samples: `madebyollin/sdxl-vae-fp16-fix` | MIT; not redistributed here |

The plate was trained against SDXL base 1.0 and only works together with it, so it is a Derivative of the Model under
that model's licence, and it is distributed under the same licence: CreativeML Open RAIL++-M (`LICENSE.md`). The use
restrictions in its paragraph 5 and Attachment A apply to every use of the plate, and to anyone you pass the plate on
to, who must also receive `LICENSE.md`. The images in `compare/`, and any you make, are outputs: under paragraph 6 the
licensor claims no rights in them, but no use of them may break the licence. The training images are CC0; the plate is
not.

## Results

Two adapters on identical data, steps and seed: a standard LoRA (the control) and the plate.

| | LoRA r16 (control) | **EctoQuant plate** |
|---|---|---|
| trainable parameters | 23,224,320 | **785,920** |
| file | 88.75 MiB (not included) | **3.06 MiB** |
| learning rate | 1e-4 | 1e-3 |
| steps | 1,500 | 1,500 |
| training time (RTX 5080, 1024 px, bf16) | 28 min | 71 min |
| training loss, mean of first 50 steps to last 50 | 0.1037 to 0.0930 | 0.1037 to 0.0933 |

Peak VRAM was not recorded.

What the samples show:

- **The plate and the LoRA give nearly the same images.** For every prompt and seed, the two adapters produce the same
  composition, objects and palette, and both differ clearly from the base model.
- **Both learned a flatter, frontal still life on a pale grey ledge, not the dark backgrounds of the source paintings.**
- **The trigger is not isolated.** Every training caption was `pdstillx, a still life oil painting`, so both adapters
  also changed the control prompt without the trigger (`a still life oil painting of flowers in a vase`). See
  `compare/control_no_trigger_seed0.jpg`.

## Samples

Each image in `compare/` shows SDXL base, LoRA and plate side by side for one prompt and seed (the same seed for all
three): 30 sampling steps, 1024 px, guidance scale 6.0.

| file | prompt |
|---|---|
| `pdstillx_tulips_seed{0,1}.jpg` | pdstillx, a still life oil painting of tulips and roses in a glass vase on a stone ledge |
| `pdstillx_lemons_silver_seed{0,1}.jpg` | pdstillx, a still life oil painting of lemons, a silver cup and a pewter plate on a table |
| `pdstillx_teapot_bread_seed{0,1}.jpg` | pdstillx, a still life oil painting of a teapot, a loaf of bread and two pears |
| `pdstillx_helmet_orange_seed{0,1}.jpg` | pdstillx, a still life oil painting of a bicycle helmet and an orange on a table |
| `control_no_trigger_seed{0,1}.jpg` | a still life oil painting of flowers in a vase (no trigger) |

## Training

- **Data:** 37 square crops of CC0 still-life paintings (National Gallery of Art open data,
  github.com/NationalGalleryOfArt/opendata), each traced to its NGA object number; 34 trained, 3 held out. No
  photographs and no people.
- **Base:** `stabilityai/stable-diffusion-xl-base-1.0` at revision `462165984030d82259a11f4367a4eed129e94a7b`, fp16
  UNet (SHA-256 of the file as loaded is in `plate.json`), with `madebyollin/sdxl-vae-fp16-fix` at revision
  `207b116dae70ace3637169f1ddd2434b91b3a8cd`.
- **Recipe:** 1,500 steps, batch 1, 1024 px, bf16, AdamW (no weight decay), seed 0, gradient checkpointing; noise prediction MSE.

## Use

The plate keys are the UNet module names of the plated linears (`down_blocks.1.attentions.0.transformer_blocks.0.attn1.to_k`
and so on), each holding float32 angles of shape `[2, in_features / 2]` for strides `[t, 1]`, where t is 64 or the
largest power of two dividing `in_features / 2`. The reference loader is `experiments/image_cartridge/train.py` in
https://github.com/EctoSpace/EctoQuant. It expects the plate at `ROOT/work/adapters/pdstillx-cartridge.safetensors`
and SDXL plus the VAE under `ROOT/models/`. One line:

```
python -B experiments/image_cartridge/train.py generate --root ROOT --name pdstillx --arms base cartridge --prompts-json prompts.json --n-seeds 2
```

`prompts.json` is a JSON list of prompt strings.

The GitHub repository also has a standalone script, `demos/image/infer.py`, and a ComfyUI node,
`comfyui_ectoquant_plate/`.

## Files

| file | |
|---|---|
| `plate.safetensors` | the plate, 560 tensors, 785,920 angles (SHA-256 `d519ee769b1abf2aafd123d70c4319b62275bb2d6b90d7e88a99a9fb2f3ef27f`) |
| `plate.json` | training manifest: recipe, losses, base UNet SHA-256 |
| `results.json` | the numbers above for both arms |
| `compare/` | 10 side-by-side sample images |
| `LICENSE.md` | CreativeML Open RAIL++-M, copied unchanged from `stabilityai/stable-diffusion-xl-base-1.0` |

Made with EctoQuant: https://github.com/EctoSpace/EctoQuant
