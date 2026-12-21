# Cartridge trainer

Teach the EctoQuant model a narrow skill with a small `.ecpl` file, on your Mac, without touching the base model.

```
python3 -B trainer/train_cartridge.py --data my_skill.jsonl --out my_skill.ecpl
native/build/ectoquant run --model models/qwen3.8-27b-v2.ecqf --ecpl my_skill.ecpl \
    --tokenizer-dir sidecars/qwen3.8-27b --prompt "..."
```

- **Data:** JSON Lines, one `{"prompt": ..., "completion": ...}` per line. A few hundred examples is typical; at least
  8. 10% are held out and scored before and after training.
- **Output:** `my_skill.ecpl` (about 340 KiB with the defaults) and `my_skill.report.json` (held-out exact match before
  and after, timings). The cartridge binds to the model it was trained on and is refused by any other.
- **Forgetting:** `--anchor-kl 1.0` (default) keeps the model close to the base on general text while it learns.
  Measured forgetting and skill numbers for the defaults are in `paper/whitepaper.md`, section 6.
- **Memory:** about 12 GB of unified memory. Run one GPU job at a time.
- **Audio:** this trainer is for the EctoQuant language model. An experimental trainer for a music model (ACE-Step
  1.5, CUDA, PyTorch) is in `experiments/audio_cartridge/`; its results are in `reports/audio_cartridge.md`.
- **Example:** `trainer/examples/toyl_sample.jsonl` (60 Python-to-Toyl translations; Toyl is a toy language invented
  for the paper's test).
