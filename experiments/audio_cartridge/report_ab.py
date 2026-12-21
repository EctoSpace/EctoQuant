"""Build the LoRA vs cartridge comparison table from train_ab and generate_ab outputs.

Example (one line):
  python report_ab.py --lora <lora run dir> --cartridge <cartridge run dir> --generated <generated dir> --out <report.md>
"""

from __future__ import annotations

import argparse
import json
import os


def load(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def fmt_time(s):
    h, rem = divmod(int(round(s)), 3600)
    m, sec = divmod(rem, 60)
    return f"{h}h {m:02d}m" if h else f"{m}m {sec:02d}s"


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--lora", required=True)
    p.add_argument("--cartridge", required=True)
    p.add_argument("--generated", required=True)
    p.add_argument("--out", required=True)
    a = p.parse_args()

    runs = {"LoRA r64 (control)": load(os.path.join(a.lora, "result.json")),
            "Audio Cartridge (plate)": load(os.path.join(a.cartridge, "result.json"))}
    rows = [
        ("Trainable parameters", lambda r: f"{r['trainable_params']:,}"),
        ("Adapter file size", lambda r: f"{r['adapter_mib']:.2f} MiB"),
        ("Learning rate", lambda r: f"{r['lr']:g}"),
        ("Optimizer steps", lambda r: f"{r['optimizer_steps']:,}"),
        ("Training time", lambda r: fmt_time(r["train_time_s"])),
        ("Time per optimizer step", lambda r: f"{r['s_per_step']:.2f} s"),
        ("Peak VRAM (allocated / reserved)", lambda r: f"{r['peak_alloc_gib']:.2f} / {r['peak_reserved_gib']:.2f} GiB"),
        ("Final train loss (last-epoch mean)", lambda r: f"{r['last_epoch_mean_loss']:.4f}"),
        ("Fixed eval loss, train clips (start to end)", lambda r: f"{r['evals'][0]['train']:.4f} to {r['evals'][-1]['train']:.4f}"),
        ("Fixed eval loss, holdout clips (start to end)", lambda r: f"{r['evals'][0]['holdout']:.4f} to {r['evals'][-1]['holdout']:.4f}"),
        ("Non-finite losses", lambda r: str(r["nonfinite_losses"])),
    ]
    names = list(runs)
    lines = ["| Metric | " + " | ".join(names) + " |", "|---|" + "---|" * len(names)]
    for label, fn in rows:
        lines.append(f"| {label} | " + " | ".join(fn(runs[n]) for n in names) + " |")

    lines.append("")
    lines.append("Eval loss curve (train / holdout):")
    lines.append("")
    tags = [e["tag"] for e in runs[names[0]]["evals"]]
    lines.append("| Point | " + " | ".join(names) + " |")
    lines.append("|---|" + "---|" * len(names))
    for i, tag in enumerate(tags):
        cells = []
        for n in names:
            ev = runs[n]["evals"]
            cells.append(f"{ev[i]['train']:.4f} / {ev[i]['holdout']:.4f}" if i < len(ev) else "")
        lines.append(f"| {tag} | " + " | ".join(cells) + " |")

    lines.append("")
    lines.append(f"Generated files: {os.path.basename(os.path.normpath(a.generated))}/ (in the working folder)")
    for arm in ("base", "lora", "cartridge"):
        mp = os.path.join(a.generated, f"manifest_{arm}.json")
        if os.path.exists(mp):
            m = load(mp)
            lines.append(f"  {arm}: {len(m['files'])} files" + (f", checks {json.dumps(m['checks'])}" if m.get("checks") else ""))
    text = "\n".join(lines) + "\n"
    with open(a.out, "w", encoding="utf-8") as f:
        f.write(text)
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
