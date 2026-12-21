# Website Asset Provenance and Licenses (`site/EctoQuant/assets/`)

Every static asset shipped under `site/EctoQuant/assets/` is inventoried below with its exact byte size, SHA-256 hash,
source, and license.

| path | bytes | SHA-256 | source & license |
|---|---:|---|---|
| `assets/audio/nocturne-base.mp3` | 640,916 | `0e30a005a2252c9124ab147f97144df75bd72cebd080331bffc6e3929158a339` | Generated with ACE-Step 1.5 Turbo (MIT base model), seed 11, no adapter. |
| `assets/audio/nocturne-lora.mp3` | 640,916 | `bb485bd4bee872398c0d21d00e3e8f0eae0d1977aa91dc3a8acc903088af541b` | Generated with ACE-Step 1.5 Turbo + rank-64 LoRA trained on CC0-tagged Chopin archive.org clips, seed 11. |
| `assets/audio/nocturne-plate.mp3` | 640,940 | `e7cc2a41bf2c85dace8a258caf86d07b701f776905a8d892258a3b00ddc8972c` | Generated with ACE-Step 1.5 Turbo + EctoQuant plate v2 (`demos/audio/plate.safetensors`), seed 11. |
| `assets/audio/virtuosic-base.mp3` | 640,916 | `b4a0675e0ef0a9f02cfeace831902029fe6ee16ce7a5e68f2b5b29af173c506c` | Generated with ACE-Step 1.5 Turbo (MIT), seed 11, no adapter. |
| `assets/audio/virtuosic-lora.mp3` | 640,916 | `a4887e9e3703a9c6f8d891d29f4f92a9f74093a550b59f5787a9fa087ac872a5` | Generated with ACE-Step 1.5 Turbo + rank-64 LoRA, seed 11. |
| `assets/audio/virtuosic-plate.mp3` | 640,940 | `3894a1dcf3bc40e89ad696803119d06baa97f91ff360cdfab0208a7a95c719ff` | Generated with ACE-Step 1.5 Turbo + EctoQuant plate v2, seed 11. |
| `assets/audio/waltz-base.mp3` | 640,916 | `5c5ba3d64eefa14717cf38823355846ded5816d8ee3cdd7b9d1de9b455bb0826` | Generated with ACE-Step 1.5 Turbo (MIT), seed 11, no adapter. |
| `assets/audio/waltz-lora.mp3` | 640,916 | `18a48fad4b6f142dccbffdc08de5340d1d581e4853a01a44adb612cc9c74a0eb` | Generated with ACE-Step 1.5 Turbo + rank-64 LoRA, seed 11. |
| `assets/audio/waltz-plate.mp3` | 640,940 | `bcd5942c5faecbdf28bd60e74c0ddb0604ace618d6fece14865a2d6bd0e02dd3` | Generated with ACE-Step 1.5 Turbo + EctoQuant plate v2, seed 11. |
| `assets/ecto-ball.webp` | 22,434 | `52f6e4f21a99e00b14eb699e3acad5c833f74f43e937f49c98322cd4fd6b3af6` | Original EctoSpace brand artwork by Bjoern Roman Kohlberger (All Rights Reserved / project branding). |
| `assets/ectoSpace-Logo-noBg.webp` | 25,118 | `310af8c8288849993e7acc03ab07df9419b34d15b71a1d90aa286c9d29a7818c` | Original EctoSpace logo by Bjoern Roman Kohlberger (All Rights Reserved / project branding). |
| `assets/fonts/OFL-Sora.txt` | 4,382 | `1ec9623d38c445eb4dfe5fcc783e0f0ee728cc97ca157ce1f8cb2b3bf9d9b0d9` | SIL Open Font License 1.1 text for Sora font. |
| `assets/fonts/OFL-SpaceGrotesk.txt` | 4,401 | `18a4de52385f6b988782639d5d0cc1326e5a8c2de9a7f01d7b20d9aedcc60943` | SIL Open Font License 1.1 text for Space Grotesk font. |
| `assets/fonts/sora-latin.woff2` | 25,240 | `3902474d3ece89c8580d5ef3325cf58753e6e45a86f9957b4dacc4fce2e7fde1` | Sora Latin webfont, SIL OFL 1.1 (`assets/fonts/OFL-Sora.txt`). |
| `assets/fonts/space-grotesk-latin.woff2` | 22,320 | `a0d054c4af557de20afd6ca59f47ab353bcaec49c63ff04b6c9d39d0f8910557` | Space Grotesk Latin webfont, SIL OFL 1.1 (`assets/fonts/OFL-SpaceGrotesk.txt`). |
| `assets/image/control_no_trigger_seed0.jpg` | 166,110 | `b94870087c83ab77429e20ee0ca07de007706a855ff520a5aeeec8f14fc7e6c9` | Generated with SDXL Base 1.0 (CreativeML Open RAIL++-M) + `madebyollin/sdxl-vae-fp16-fix` (MIT), LoRA/plate trained on NGA CC0 1.0 Open Access still-life crops. |
| `assets/image/pdstillx_lemons_silver_seed0.jpg` | 139,700 | `42c44b028f743ff722317e1ec90611e601fa1716f947c60dd55de6c2d8dc8cfa` | Generated with SDXL Base 1.0 (CreativeML Open RAIL++-M) + `madebyollin/sdxl-vae-fp16-fix` (MIT), LoRA/plate trained on NGA CC0 1.0 Open Access still-life crops. |
| `assets/image/pdstillx_teapot_bread_seed0.jpg` | 124,788 | `b54f0124eba64a87138281744b9d6f72f5db42b204a4fccc27a4da486df5e731` | Generated with SDXL Base 1.0 (CreativeML Open RAIL++-M) + `madebyollin/sdxl-vae-fp16-fix` (MIT), LoRA/plate trained on NGA CC0 1.0 Open Access still-life crops. |

Notes:
- Audio training data was fetched with `experiments/audio_cartridge/fetch_archive_item.py`, which filters for
  `creativecommons.org/publicdomain/zero/1.0` and `mark/1.0` metadata tags on archive.org. The per-file archive
  manifest (94 included CC0 files with verified MD5 and SHA-256 hashes, 10 exclusions with reasons; item
  `musopen-chopin`) is committed at `demos/audio/chopin_licence_manifest.json`.
- SDXL outputs and adapter weights inherit the CreativeML Open RAIL++-M use restrictions of
  `stabilityai/stable-diffusion-xl-base-1.0`.
