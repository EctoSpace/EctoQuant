#!/usr/bin/env python3
"""Print a compact table of scan.json (and vocals.json when present) for review. Paths come from arguments."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", required=True, help="working folder that holds scan.json")
    ap.add_argument("--rejects", action="store_true", help="also list rejected windows")
    a = ap.parse_args()
    out = Path(a.out)
    scan = json.loads((out / "scan.json").read_text(encoding="utf-8"))
    vpath = out / "vocals.json"
    voc = json.loads(vpath.read_text(encoding="utf-8")) if vpath.is_file() else {}
    print("clip                           bpm     lrT    lrB  agree res_ms drift%  offb kick bars  dur  key          corr  marg temperley    halves                 tune  harm  sub  cent  rms  voc_db act")
    for r in scan["windows"]:
        if not r["ok"]:
            if a.rejects:
                print(f"{r['source'][:18]:18s} @{r['window_start_s']:7.0f}s  REJECT: {r.get('reject')}  bpm={r.get('bpm', 0):.2f}")
            continue
        v = voc.get(r["clip"], {})
        halves = f"{r['key_first_half']}/{r['key_second_half']}"
        drift = 100 * r["grid_half_drift"] if r["grid_half_drift"] is not None else float("nan")
        print(f"{r['clip'][:-4]:30s} {r['bpm']:6.2f} {r['bpm_librosa_tempo']:6.1f} {r['bpm_librosa_beats']:6.1f} {str(r['bpm_estimators_agree'])[0]:>4s}"
              f" {r['grid_resid_ms']:6.2f} {drift:6.3f} {r['offbeat_ratio']:5.2f} {r['kick_presence']:4.2f} {r['bars']:4d} {r['duration_s']:5.1f}"
              f"  {r['key']:11s} {r['corr']:5.2f} {r['margin']:5.2f} {r['key_temperley']:11s}  {halves:22s} {r['tuning_cents']:5.0f} {r['harmonic_ratio']:5.2f}"
              f" {r['sub_ratio']:4.2f} {r['centroid_hz']:5.0f} {r['rms_dbfs']:5.1f}  {v.get('vocal_rel_db', float('nan')):6.1f} {v.get('vocal_active_frac', float('nan')):4.2f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
