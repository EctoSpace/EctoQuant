"""Objective companion to the listening test: spectral balance and level of the generated tracks.

The metric is fixed here, before looking at any result:
  * band energy shares: low < 250 Hz, mid 250 Hz to 4 kHz, high > 4 kHz (fractions of total power)
  * spectral centroid in Hz (power weighted)
  * level: RMS in dBFS, peak in dBFS, and the share of samples at or above 0.99 of full scale
Power spectra are Welch estimates per channel, summed over channels (no mono fold-down, so nothing cancels).

Generated files are paired by prompt and seed (the file name minus its arm suffix), so LoRA and the cartridge
are compared on exactly the same prompt and seed. The training clips can be given as a style reference;
they did not pass through the model's audio decoder, so "closer to them" is a hint, not a quality score.

Two outputs: a private JSON with per-file numbers (file names included) and a repo JSON with aggregates only.
"""
import argparse
import glob
import json
import os

import numpy as np
import soundfile as sf
from scipy.signal import welch

BANDS = (("low", 0.0, 250.0), ("mid", 250.0, 4000.0), ("high", 4000.0, None))
ARMS = ("base", "lora", "cartridge")
METRICS = ("low", "mid", "high", "centroid_hz", "rms_dbfs", "peak_dbfs", "near_full_scale")


def measure(path: str) -> dict:
    x, sr = sf.read(path, always_2d=True, dtype="float64")
    total = None
    for ch in range(x.shape[1]):
        fr, p = welch(x[:, ch], fs=sr, nperseg=4096)
        total = p if total is None else total + p
    psum = float(total.sum())
    out = {}
    for name, lo, hi in BANDS:
        m = (fr >= lo) & (fr < hi) if hi is not None else (fr >= lo)
        out[name] = float(total[m].sum() / psum)
    out["centroid_hz"] = float((fr * total).sum() / psum)
    rms = float(np.sqrt(np.mean(x ** 2)))
    peak = float(np.max(np.abs(x)))
    out["rms_dbfs"] = 20.0 * np.log10(max(rms, 1e-12))
    out["peak_dbfs"] = 20.0 * np.log10(max(peak, 1e-12))
    out["near_full_scale"] = float(np.mean(np.abs(x) >= 0.99))
    out["sr"] = int(sr)
    return out


def med(rows: list, key: str) -> float:
    return float(np.median([r[key] for r in rows]))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--generated", required=True, help="folder with *_base.wav, *_lora.wav, *_cartridge.wav")
    ap.add_argument("--reference", default=None, help="optional folder of training clips (*.wav)")
    ap.add_argument("--out-private", required=True, help="per-file JSON, keep outside the repo")
    ap.add_argument("--out", required=True, help="aggregate JSON for the repo (no names)")
    a = ap.parse_args()

    per = {arm: {} for arm in ARMS}
    for path in sorted(glob.glob(os.path.join(a.generated, "*.wav"))):
        stem = os.path.splitext(os.path.basename(path))[0]
        for arm in ARMS:
            if stem.endswith("_" + arm):
                per[arm][stem[: -len(arm) - 1]] = measure(path)
    keys = sorted(set(per["lora"]) & set(per["cartridge"]) & set(per["base"]))
    ref = [measure(p) for p in sorted(glob.glob(os.path.join(a.reference, "*.wav")))] if a.reference else []

    agg = {"metric": {"bands_hz": [[n, lo, hi] for n, lo, hi in BANDS], "welch_nperseg": 4096,
                      "near_full_scale_threshold": 0.99, "channels": "power summed over channels"},
           "n_pairs": len(keys), "arms": {}, "pairs_lora_minus_cartridge": {}, "pairs_cartridge_minus_base": {}}
    for arm in ARMS:
        rows = [per[arm][k] for k in keys]
        agg["arms"][arm] = {m: med(rows, m) for m in METRICS}
    if ref:
        agg["arms"]["training_clips"] = {m: med(ref, m) for m in METRICS}
        agg["n_training_clips"] = len(ref)
    for label, (hi_arm, lo_arm) in (("pairs_lora_minus_cartridge", ("lora", "cartridge")),
                                    ("pairs_cartridge_minus_base", ("cartridge", "base"))):
        for m in METRICS:
            d = np.array([per[hi_arm][k][m] - per[lo_arm][k][m] for k in keys])
            md = float(np.median(d))
            agg[label][m] = {"median_diff": md, "same_sign_as_median": int(np.sum(np.sign(d) == np.sign(md))),
                             "min": float(d.min()), "max": float(d.max())}

    with open(a.out_private, "w", encoding="utf-8") as f:
        json.dump({"per_file": per, "pairs": keys, "reference": ref}, f, indent=1)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out, "w", encoding="utf-8") as f:
        json.dump(agg, f, indent=1)

    print("pairs:", len(keys), " training clips:", len(ref))
    cols = ["base", "lora", "cartridge"] + (["training_clips"] if ref else [])
    print("metric".ljust(16) + "".join(c.rjust(16) for c in cols) + "  lora-cart (same sign/n)")
    for m in METRICS:
        p = agg["pairs_lora_minus_cartridge"][m]
        print(m.ljust(16) + "".join(("%.4f" % agg["arms"][c][m]).rjust(16) for c in cols)
              + "  %+.4f (%d/%d)" % (p["median_diff"], p["same_sign_as_median"], len(keys)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
