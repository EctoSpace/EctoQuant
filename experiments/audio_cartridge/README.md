# Audio cartridge experiment

Puts the Butterfly plate (`spec/FORMAT_SPEC.md` section 6: rotation angles only, no scale) in front of the attention
linears of ACE-Step 1.5, an audio diffusion model, and compares it with a standard LoRA on the same data. Results and
discoveries: [`reports/audio_cartridge.md`](../../reports/audio_cartridge.md). Numbers: `results/summary.json`.

Only scripts live here. Audio, clips, captions, prompts, trained adapters and generated tracks belong in a private
working folder outside every git repository, and no script has a personal path in it: everything comes from arguments.
ACE-Step is imported from a clean checkout and is never modified; its checkpoint folder is only read.

## Scripts

| script | does |
|---|---|
| `prep_selftest.py` | checks the tempo and key measurements on synthetic audio with known answers |
| `prep_scan.py --src SRC --out WORK` | finds beat-aligned 30 to 45 s candidate clips in long recordings and measures BPM and key |
| `prep_vocals.py --out WORK` | measures vocal content per candidate with a stem separator |
| `prep_select.py --out WORK --trigger TAG` | picks training and held-out clips, writes captions (only measured values) and `dataset.json` |
| `prep_verify.py --out WORK --trigger TAG` | checks every clip and caption before training |
| `show_scan.py --out WORK` | prints the scan as a table |
| `plate.py` | the plate: `butterfly()`, a dense reference matrix, and `Cartridge`, which hooks the 192 target linears |
| `test_plate.py [--json OUT]` | unit test: length kept, exact identity at zero angles, matches the dense matrix, hook, gradient, save and load |
| `train_ab.py --arm lora\|cartridge` | trains one arm with ACE-Step's own loss, optimizer and scheduler; the same seed gives both arms the same data order, timesteps and noise |
| `generate_ab.py --arm base\|lora\|cartridge` | renders the test prompts (from a private `--prompts-json`) with fixed seeds; for the cartridge it first proves the plate is live |
| `report_ab.py` | writes the comparison table as markdown |
| `export_results.py --work-dir WORK --probe-eval-train-n N` | copies the numbers only (no paths, captions or prompts) into `results/summary.json` |
| `spectral_balance.py --generated DIR [--reference CLIPS] --out-private P --out OUT` | band energy (below 250 Hz, 250 Hz to 4 kHz, above 4 kHz), spectral centroid and level of every track, paired by prompt and seed; per-file numbers go to the private file, medians only to `results/spectral_balance.json` |

The training tensors are made from the selected clips with ACE-Step's own preprocessing (`train.py ... --preprocess`).
`train_ab.py` must run with the private working folder as the current directory, because ACE-Step's dataset loader
only reads files under it.

## Requirements

A CUDA GPU with 16 GB (both arms peak under 5 GiB with gradient checkpointing), a clean ACE-Step 1.5 checkout with
its virtual environment, and its turbo checkpoint. Commands are in the results report, section Reproduce.
