#!/usr/bin/env python3
"""Measure how much vocal content each candidate clip has, using the Demucs htdemucs stem separator.

For every clip in <out>/candidates this separates the vocal stem and records two numbers in <out>/vocals.json:
  vocal_rel_db       level of the vocal stem relative to the full mix, in dB (very negative = no vocals)
  vocal_active_frac  share of one-second frames where the vocal stem is within 20 dB of the mix level
The numbers decide which clips can honestly be captioned [Instrumental] and which must be flagged for a human to
confirm lyrics. A separator can leak synth leads into the vocal stem, so the numbers are evidence, not proof.
Nothing here is specific to one machine: all paths come from arguments.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True, help="private working folder that holds candidates/")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()

    import soundfile as sf
    import torch
    from demucs.apply import apply_model
    from demucs.pretrained import get_model

    out = Path(a.out)
    files = sorted((out / "candidates").glob("*.wav"))
    if a.limit:
        files = files[: a.limit]
    vpath = out / "vocals.json"
    res = json.loads(vpath.read_text(encoding="utf-8")) if vpath.is_file() else {}
    model = get_model("htdemucs").to(a.device).eval()
    vi = model.sources.index("vocals")
    t = time.time()
    for i, f in enumerate(files):
        if f.name in res:
            continue
        wav, sr = sf.read(str(f), dtype="float32", always_2d=True)
        if sr != model.samplerate:
            raise SystemExit(f"{f.name}: sample rate {sr}, the model wants {model.samplerate}")
        x = torch.from_numpy(wav.T.copy())
        ref = x.mean(0)
        xn = (x - ref.mean()) / (ref.std() + 1e-8)
        with torch.no_grad():
            st = apply_model(model, xn[None].to(a.device), split=True, overlap=0.25, progress=False)[0]
        voc = (st[vi] * ref.std() + ref.mean()).mean(0).cpu().numpy()
        mix = wav.mean(axis=1)
        n = (len(mix) // sr) * sr
        fv = np.sqrt(np.mean(voc[:n].reshape(-1, sr) ** 2, axis=1)) + 1e-9
        fm = np.sqrt(np.mean(mix[:n].reshape(-1, sr) ** 2, axis=1)) + 1e-9
        rel = 20 * np.log10(np.sqrt(np.mean(voc ** 2)) / (np.sqrt(np.mean(mix ** 2)) + 1e-9) + 1e-9)
        res[f.name] = {"vocal_rel_db": float(rel), "vocal_active_frac": float(np.mean(20 * np.log10(fv / fm) > -20.0)),
                       "vocal_peak_frame_rel_db": float(np.max(20 * np.log10(fv / fm)))}
        if (i + 1) % 20 == 0 or i + 1 == len(files):
            vpath.write_text(json.dumps(res, indent=1), encoding="utf-8")
            print(f"  {i + 1}/{len(files)} clips, {time.time() - t:.0f} s, peak VRAM {torch.cuda.max_memory_allocated() / 2 ** 30:.2f} GiB"
                  if a.device.startswith("cuda") else f"  {i + 1}/{len(files)} clips, {time.time() - t:.0f} s", flush=True)
    vpath.write_text(json.dumps(res, indent=1), encoding="utf-8")
    v = np.array([r["vocal_rel_db"] for r in res.values()])
    print(f"wrote vocals.json for {len(res)} clips; vocal_rel_db percentiles 10/50/90: "
          f"{np.percentile(v, 10):.1f} / {np.percentile(v, 50):.1f} / {np.percentile(v, 90):.1f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
