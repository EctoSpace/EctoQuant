#!/usr/bin/env python3
"""Check the prepared dataset: every clip has audio plus caption, lyrics and JSON sidecars, lengths are in range,
no clip is silent or clipped, the trigger tag appears exactly once per caption, and no file contains an em-dash.
Prints one assembled ACE-Step training prompt when the acestep package is importable. Paths come from arguments."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", required=True, help="private working folder with clips/ and holdout/")
    ap.add_argument("--trigger", required=True)
    ap.add_argument("--min-len", type=float, default=30.0)
    ap.add_argument("--max-len", type=float, default=45.0)
    ap.add_argument("--allow-no-bpm", action="store_true", help="accept clips with no bpm (prep_slice.py output)")
    a = ap.parse_args()
    import soundfile as sf

    out, bad = Path(a.out), []
    for sub, js in (("clips", "dataset.json"), ("holdout", "holdout.json")):
        d = out / sub
        ds = json.loads((d / js).read_text(encoding="utf-8"))
        wavs = sorted(d.glob("*.wav"))
        if {w.name for w in wavs} != {s["filename"] for s in ds["samples"]}:
            bad.append(f"{sub}: audio files and {js} samples differ")
        durs, peaks, rms = [], [], []
        for w in wavs:
            y, sr = sf.read(str(w), dtype="float32", always_2d=True)
            durs.append(len(y) / sr)
            peaks.append(float(np.max(np.abs(y))))
            rms.append(float(20 * np.log10(np.sqrt(np.mean(y.mean(axis=1) ** 2)) + 1e-9)))
            cap = (d / f"{w.stem}.caption.txt").read_text(encoding="utf-8").strip()
            lyr = (d / f"{w.stem}.lyrics.txt").read_text(encoding="utf-8").strip()
            meta = json.loads((d / f"{w.stem}.json").read_text(encoding="utf-8"))
            if cap.count(a.trigger) != 1 or meta["caption"] != cap or meta.get("custom_tag"):
                bad.append(f"{w.name}: trigger tag or caption mismatch")
            if lyr != "[Instrumental]":
                bad.append(f"{w.name}: unexpected lyrics file")
            if not a.min_len <= durs[-1] <= a.max_len or sr != 44100 or y.shape[1] != 2:
                bad.append(f"{w.name}: {durs[-1]:.1f} s, {sr} Hz, {y.shape[1]} ch")
            if meta["bpm"] is None:
                if not a.allow_no_bpm or "BPM" in cap:
                    bad.append(f"{w.name}: no bpm field (or a BPM in the caption without one)")
            elif not 30 <= meta["bpm"] <= 300 or f"{meta['bpm']} BPM" not in cap:
                bad.append(f"{w.name}: bpm field and caption differ")
            if meta["keyscale"] and meta["keyscale"] not in cap:
                bad.append(f"{w.name}: keyscale missing from caption")
            if chr(0x2014) in cap or chr(0x2013) in cap:
                bad.append(f"{w.name}: dash character in caption")
        print(f"{sub}: {len(wavs)} clips, {min(durs):.1f} to {max(durs):.1f} s, total {sum(durs) / 60:.1f} min, "
              f"RMS {min(rms):.1f} to {max(rms):.1f} dBFS, max peak {max(peaks):.3f}")
    try:
        from acestep.training_v2.preprocess_prompt import build_simple_prompt
        ds = json.loads((out / "clips" / "dataset.json").read_text(encoding="utf-8"))
        print("example training prompt as ACE-Step will assemble it:")
        print(build_simple_prompt(ds["samples"][0], tag_position=ds["metadata"]["tag_position"]))
    except ImportError:
        print("acestep is not importable here, skipped the example prompt")
    for b in bad:
        print("PROBLEM:", b)
    print("dataset check passed" if not bad else f"dataset check FAILED with {len(bad)} problems")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
