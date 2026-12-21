"""Audio health check for generated tracks: clipping, noise and smear, against base and LoRA.

Nobody has to listen for these numbers. Each file gets:
  * peak_dbfs and clip_frac: true sample peak, and the share of samples at or above 0.999 of full scale
  * flatness: median per-frame spectral flatness (geometric over arithmetic mean of power, 50 Hz to 16 kHz);
    white noise is near 1, a clean piano note is near 0, so a rise means hiss or broadband noise
  * hf_flatness: the same, 4 kHz to 16 kHz only, where added noise shows first
  * onset_sharpness: 95th over 50th percentile of positive log-mel spectral flux; attacks blurred in time
    (smear) pull the peaks down toward the median
  * hf8k_db: share of power above 8 kHz in dB; a dull, smeared render loses it, broadband distortion adds it
  * dist_base_db, dist_lora_db: mean absolute difference of the long-term log-mel spectrum against the base and
    LoRA render of the same prompt and seed, in dB (frame-by-frame distance is meaningless across different notes)

Thresholds are not constants. They come from a reference folder of base and LoRA renders (names
<prompt>_seed<n>_<arm>.wav). For every metric the tolerance is the --pct percentile of the base to LoRA
difference over the reference pairs (log ratio for flatness and onset, dB for hf8k). A test file is judged
against the base and LoRA render of its own prompt and seed:
  * SMEARED when onset_sharpness or hf8k_db falls below the lower of base and LoRA by more than the tolerance
  * NOISY when flatness, hf_flatness or hf8k_db rises above the higher of base and LoRA by more than the tolerance
  * CLIPPED when any sample reaches 0.999 of full scale
Without --base and --lora only clipping is judged. ACE-Step peak-normalizes its output, so internal clipping
before that step is not visible here; noise and smear are.

Example (one line):
  python audio_health.py --ref-dir <generated> --base b.wav --lora l.wav --test x.wav y.wav --json out.json
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import re
import sys

import numpy as np
import soundfile as sf
from scipy.signal import stft

N_FFT = 2048
HOP = 512
N_MELS = 96
FMIN, FMAX = 50.0, 16000.0
METRICS = ("peak_dbfs", "clip_frac", "flatness", "hf_flatness", "onset_sharpness", "hf8k_db")
# Paired rules: metric -> (compare in log ratio, too low means smeared, too high means noisy).
RULES = {"onset_sharpness": (True, True, False), "hf8k_db": (False, True, True), "flatness": (True, False, True), "hf_flatness": (True, False, True)}
_CACHE: dict = {}


def mel_filters(sr: int) -> tuple:
    """Triangular mel filterbank on the STFT bins, slaney mel scale, unit peak."""
    def hz2mel(f):
        return 2595.0 * np.log10(1.0 + np.asarray(f) / 700.0)

    def mel2hz(m):
        return 700.0 * (10.0 ** (np.asarray(m) / 2595.0) - 1.0)

    freqs = np.fft.rfftfreq(N_FFT, 1.0 / sr)
    pts = mel2hz(np.linspace(hz2mel(FMIN), hz2mel(min(FMAX, sr / 2)), N_MELS + 2))
    fb = np.zeros((N_MELS, len(freqs)))
    for i in range(N_MELS):
        lo, mid, hi = pts[i], pts[i + 1], pts[i + 2]
        up = (freqs - lo) / max(mid - lo, 1e-9)
        down = (hi - freqs) / max(hi - mid, 1e-9)
        fb[i] = np.clip(np.minimum(up, down), 0.0, None)
    return fb, freqs


def analyse(path: str) -> dict:
    """Metrics plus the long-term log-mel spectrum of one file (cached by path)."""
    if path in _CACHE:
        return _CACHE[path]
    x, sr = sf.read(path, always_2d=True, dtype="float64")
    peak = float(np.abs(x).max())
    clip = float((np.abs(x) >= 0.999).mean())
    mono = x.mean(axis=1)
    _f, _t, z = stft(mono, fs=sr, nperseg=N_FFT, noverlap=N_FFT - HOP, boundary=None, padded=False)
    pw = np.abs(z) ** 2 + 1e-12
    fb, freqs = mel_filters(sr)
    eps = 1e-12

    def flat(lo, hi):
        band = pw[(freqs >= lo) & (freqs < hi)]
        g = np.exp(np.log(band).mean(axis=0))
        a = band.mean(axis=0)
        loud = a > a.max() * 1e-6  # ignore digital silence frames
        return float(np.median((g / a)[loud])) if loud.any() else 0.0

    mel = fb @ pw
    logmel = 10.0 * np.log10(mel + eps)
    flux = np.clip(np.diff(logmel, axis=1), 0.0, None).mean(axis=0)
    p50 = float(np.percentile(flux, 50))
    p95 = float(np.percentile(flux, 95))
    ltas = 10.0 * np.log10(mel.mean(axis=1) + eps)
    out = {
        "peak_dbfs": 20.0 * np.log10(max(peak, 1e-12)),
        "clip_frac": clip,
        "flatness": flat(FMIN, FMAX),
        "hf_flatness": flat(4000.0, FMAX),
        "onset_sharpness": p95 / max(p50, 1e-9),
        "hf8k_db": float(10.0 * np.log10(pw[freqs >= 8000.0].sum() / pw.sum())),
        "_ltas": ltas,
    }
    _CACHE[path] = out
    return out


def ltas_dist(a: dict, b: dict) -> float:
    """Mean absolute dB difference of two long-term mel spectra after matching overall level."""
    d = a["_ltas"] - b["_ltas"]
    return float(np.abs(d - np.median(d)).mean())


def diff(k: str, a: float, b: float) -> float:
    """a minus b on the scale the rule for k uses."""
    log = RULES[k][0]
    return float(np.log(max(a, 1e-9) / max(b, 1e-9))) if log else float(a - b)


def reference(ref_dir: str, pct: float) -> dict:
    """Paired tolerances from the base and LoRA renders of the same prompt and seed in ref_dir."""
    pairs = []
    for f in sorted(glob.glob(os.path.join(ref_dir, "*_base.wav"))):
        g = re.sub(r"_base\.wav$", "_lora.wav", f)
        if os.path.exists(g):
            pairs.append((analyse(f), analyse(g)))
    if not pairs:
        raise SystemExit(f"[FAIL] no base/lora pairs in {ref_dir}")
    tol = {k: float(np.percentile([abs(diff(k, b[k], l[k])) for b, l in pairs], pct)) for k in RULES}
    return {"n_pairs": len(pairs), "pct": pct, "tol": tol,
            "max_base_lora_db": float(max(ltas_dist(b, l) for b, l in pairs))}


def check(path: str, base: str, lora: str, ref: dict) -> dict:
    m = analyse(path)
    row = {k: round(float(m[k]), 6) for k in METRICS}
    flags = []
    if base and lora:
        mb, ml = analyse(base), analyse(lora)
        row["dist_base_db"] = round(ltas_dist(m, mb), 3)
        row["dist_lora_db"] = round(ltas_dist(m, ml), 3)
        if ref and path not in (base, lora):
            for k, (_log, low_bad, high_bad) in RULES.items():
                lo, hi = min(mb[k], ml[k]), max(mb[k], ml[k])
                if low_bad and m[k] < lo and diff(k, lo, m[k]) > ref["tol"][k]:
                    flags.append(f"{k} low")
                if high_bad and m[k] > hi and diff(k, m[k], hi) > ref["tol"][k]:
                    flags.append(f"{k} high")
    if m["clip_frac"] > 0.0:
        flags.append("clipping")
    smeared = any(f.endswith("low") for f in flags)
    noisy = any(f.endswith("high") for f in flags)
    row["flags"] = sorted(set(flags))
    row["verdict"] = "+".join(v for v, on in (("NOISY", noisy), ("SMEARED", smeared), ("CLIPPED", "clipping" in flags)) if on) or "OK"
    return row


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--test", nargs="+", required=True, help="wav files to check")
    p.add_argument("--base", default="", help="base render of the same prompt and seed")
    p.add_argument("--lora", default="", help="LoRA render of the same prompt and seed")
    p.add_argument("--ref-dir", default="", help="folder of *_base.wav and *_lora.wav renders that set the thresholds")
    p.add_argument("--pct", type=float, default=90.0, help="percentile of the base to LoRA differences used as tolerance")
    p.add_argument("--json", default="", help="write the rows and thresholds here")
    a = p.parse_args()
    ref = reference(a.ref_dir, a.pct) if a.ref_dir else {}
    rows = {}
    for f in ([a.base] if a.base else []) + ([a.lora] if a.lora else []) + list(a.test):
        rows[os.path.basename(f)] = check(f, a.base, a.lora, ref)
    if ref:
        tol = "  ".join(f"{k} {v:.3f}{'' if RULES[k][0] else ' dB'}" for k, v in ref["tol"].items())
        print(f"[REF] {ref['n_pairs']} base/lora pairs, p{ref['pct']:g} tolerance: {tol} (log ratio unless dB)")
    print(f"{'file':44s} {'peak':>7s} {'clip':>8s} {'flat':>7s} {'hfflat':>7s} {'onset':>6s} {'hf8k':>6s} {'d_base':>7s} {'d_lora':>7s}  verdict")
    for name, r in rows.items():
        print(f"{name:44s} {r['peak_dbfs']:7.2f} {r['clip_frac']:8.2e} {r['flatness']:7.4f} {r['hf_flatness']:7.4f} "
              f"{r['onset_sharpness']:6.2f} {r['hf8k_db']:6.1f} {r.get('dist_base_db', float('nan')):7.3f} {r.get('dist_lora_db', float('nan')):7.3f}  "
              f"{r['verdict']} {','.join(r['flags'])}")
    if a.json:
        out = {"thresholds": ref or None, "files": rows}
        with open(a.json, "w", encoding="utf-8") as fh:
            json.dump(out, fh, indent=1)
    return 0


if __name__ == "__main__":
    sys.exit(main())
