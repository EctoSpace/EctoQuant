#!/usr/bin/env python3
"""Cut 30 to 45 s training clips from whole recordings without a steady beat (solo piano, classical, ambient).

prep_scan.py and prep_select.py expect long DJ mixes with a kick on every beat. This script is the counterpart for
separate pieces: each source file is one work. It cuts every work into consecutive clips that end at the quietest
point of the allowed window, drops clips with long silences, then picks clips so that held-out works never share a
work with training clips (the holdout loss then measures something the plate did not see).

Captions hold only what is known or measured: the trigger tag, the --style words (known from the source), a tone
word from the measured spectral centroid (terciles over the selected training clips) and the key when it passes the
same key gates as prep_select.py. No tempo is written: tempo is not steady in this kind of music, so bpm stays empty
and ACE-Step sees "bpm: N/A". Output layout and dataset.json schema match prep_select.py, so prep_verify.py
(with --allow-no-bpm) and ACE-Step's preprocessing read it unchanged. --src and --out must be private folders.
"""
from __future__ import annotations

import argparse
import json
import random
import re
import subprocess
import sys
from pathlib import Path

import numpy as np

SR = 44100
SR_AN = 22050
HOP_S = 0.05


def decode(ffmpeg: str, path: Path) -> np.ndarray:
    cmd = [ffmpeg, "-v", "error", "-i", str(path), "-f", "f32le", "-acodec", "pcm_f32le", "-ac", "2", "-ar", str(SR), "-"]
    raw = subprocess.run(cmd, capture_output=True, check=True).stdout
    return np.frombuffer(raw, dtype=np.float32).reshape(-1, 2)


def envelope_db(y: np.ndarray) -> np.ndarray:
    hop = int(SR * HOP_S)
    m = y.mean(axis=1)
    n = len(m) // hop
    e = np.sqrt(np.mean(m[: n * hop].reshape(n, hop) ** 2, axis=1))
    return 20 * np.log10(e + 1e-9)


def cut_points(env: np.ndarray, a) -> list[tuple[int, int]]:
    """Consecutive [start, end) frame ranges; each end sits at the quietest 250 ms inside the allowed window."""
    active = np.where(env > env.max() - a.active_db)[0]
    if len(active) == 0:
        return []
    k = max(1, int(0.25 / HOP_S))
    smooth = np.convolve(env, np.ones(k) / k, mode="same")
    lo, hi = int(a.min_len / HOP_S), int(a.max_len / HOP_S)
    start, last, out = int(active[0]), int(active[-1]), []
    while start + lo <= last:
        w = smooth[start + lo: min(start + hi, last) + 1]
        if len(w) == 0:
            break
        end = start + lo + int(np.argmin(w))
        out.append((start, end))
        start = end
    return out


def clip_ok(env_clip: np.ndarray, a) -> bool:
    ref = 10 * np.log10(np.mean(10 ** (env_clip / 10)) + 1e-12)
    return bool(np.mean(env_clip < ref - a.silence_db) <= a.max_silent_frac)


def key_gates(r: dict, a) -> list[str]:
    f = []
    if r["corr"] < a.min_corr:
        f.append("key_corr")
    if r["margin"] < a.min_margin:
        f.append("key_margin")
    if r["key"] != r["key_temperley"]:
        f.append("key_profiles_disagree")
    if not (r["key_first_half"] == r["key"] == r["key_second_half"]):
        f.append("key_halves_disagree")
    if abs(r["tuning_cents"]) > a.max_tuning:
        f.append("between_keys_tuning")
    return f


def centroid_hz(yc: np.ndarray) -> float:
    spec = np.abs(np.fft.rfft(yc[: SR * 30] * np.hanning(min(len(yc), SR * 30)))) ** 2
    f = np.fft.rfftfreq(min(len(yc), SR * 30), 1 / SR)
    return float(np.sum(f * spec) / (np.sum(spec) + 1e-12))


def slug(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9]+", "", Path(name).stem)[:40] or "work"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", required=True, help="folder with one audio file per work")
    ap.add_argument("--out", required=True, help="private working folder (outside any git repo)")
    ap.add_argument("--trigger", required=True)
    ap.add_argument("--style", required=True, help="comma separated caption words known from the source, e.g. 'solo piano, classical'")
    ap.add_argument("--genre", default="classical")
    ap.add_argument("--train-n", type=int, default=64)
    ap.add_argument("--holdout-works", type=int, default=8, help="works kept out of training; one clip each is the holdout")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--min-len", type=float, default=30.5)
    ap.add_argument("--max-len", type=float, default=44.5)
    ap.add_argument("--active-db", type=float, default=45.0, help="frames this far below the loudest frame count as silence at the ends")
    ap.add_argument("--silence-db", type=float, default=30.0)
    ap.add_argument("--max-silent-frac", type=float, default=0.08)
    ap.add_argument("--min-corr", type=float, default=0.65)
    ap.add_argument("--min-margin", type=float, default=0.10)
    ap.add_argument("--max-tuning", type=float, default=35.0)
    ap.add_argument("--target-rms-db", type=float, default=-16.0)
    ap.add_argument("--ffmpeg", default="ffmpeg")
    a = ap.parse_args()

    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from prep_scan import measure_key  # same key measurement as the house data
    import soundfile as sf

    src, out = Path(a.src), Path(a.out)
    exts = {".m4a", ".mp3", ".flac", ".wav", ".ogg"}
    works = sorted(p for p in src.iterdir() if p.suffix.lower() in exts)
    print(f"{len(works)} works", flush=True)

    # Pass 1: cut points per work (envelope only, cheap).
    cand: dict[str, list[tuple[float, float]]] = {}
    for p in works:
        y = decode(a.ffmpeg, p)
        env = envelope_db(y)
        cand[p.name] = [(s * HOP_S, e * HOP_S) for s, e in cut_points(env, a) if clip_ok(env[s:e], a)]
        print(f"  {p.name}: {len(y) / SR:.0f} s, {len(cand[p.name])} clips", flush=True)
    usable = [w for w in cand if cand[w]]

    rng = random.Random(a.seed)
    order = sorted(usable)
    rng.shuffle(order)
    hold_works, train_works = sorted(order[: a.holdout_works]), sorted(order[a.holdout_works:])
    # Training: one clip per work round robin (random clip within the work) until train_n clips.
    picks: list[tuple[str, float, float]] = []
    pools = {w: rng.sample(cand[w], len(cand[w])) for w in train_works}
    while len(picks) < a.train_n and any(pools.values()):
        for w in train_works:
            if pools[w] and len(picks) < a.train_n:
                s, e = pools[w].pop()
                picks.append((w, s, e))
    holds = [(w, *rng.choice(cand[w])) for w in hold_works]

    def measure(w: str, s: float, e: float) -> dict:
        import librosa

        y = decode(a.ffmpeg, src / w)[int(s * SR): int(e * SR)]
        yc = y.mean(axis=1)
        # Same analysis rate as prep_scan.py (22050 Hz mono); the clip itself keeps 44.1 kHz stereo.
        k = measure_key(librosa.resample(yc, orig_sr=SR, target_sr=SR_AN, res_type="soxr_hq"), SR_AN)
        print(f"  measured {w} at {s:.0f} s: {k['key']} corr {k['corr']:.2f}", flush=True)
        k["key_flags"] = key_gates(k, a)
        k["key_ok"] = not k["key_flags"]
        return {"work": w, "start_s": round(s, 2), "duration_s": round(e - s, 2), "centroid_hz": centroid_hz(yc),
                **k, "_y": y}

    tr = [measure(*t) for t in picks]
    ho = [measure(*t) for t in holds]
    c = np.array([r["centroid_hz"] for r in tr])
    cuts = (float(np.quantile(c, 1 / 3)), float(np.quantile(c, 2 / 3)))
    style = [s.strip() for s in a.style.split(",") if s.strip()]

    def caption(r: dict) -> str:
        t = 0 if r["centroid_hz"] < cuts[0] else (1 if r["centroid_hz"] < cuts[1] else 2)
        parts = [a.trigger, *style, ("dark, warm tone", "balanced tone", "bright, clear tone")[t], "instrumental"]
        if r["key_ok"]:
            parts.append(r["key"])
        return ", ".join(parts)

    def write(rows: list[dict], d: Path) -> list[dict]:
        d.mkdir(parents=True, exist_ok=True)
        samples = []
        for r in sorted(rows, key=lambda r: (r["work"], r["start_s"])):
            y = r.pop("_y")
            name = f"{slug(r['work'])}_{int(r['start_s']):05d}s.wav"
            rms_db = 20 * np.log10(np.sqrt(np.mean(y.mean(axis=1) ** 2)) + 1e-9)
            peak_db = 20 * np.log10(np.max(np.abs(y)) + 1e-9)
            gain_db = float(np.clip(a.target_rms_db - rms_db, -6.0, max(0.0, -0.2 - peak_db)))
            sf.write(str(d / name), y * 10 ** (gain_db / 20), SR, subtype="PCM_16")
            cap = caption(r)
            meta = {"filename": name, "audio_path": name, "caption": cap, "lyrics": "[Instrumental]", "genre": a.genre,
                    "bpm": None, "keyscale": r["key"] if r["key_ok"] else "", "timesignature": "",
                    "duration": int(round(r["duration_s"])), "is_instrumental": True, "language": "unknown", "custom_tag": ""}
            measured = {k: v for k, v in r.items()}
            measured["gain_db_applied"] = gain_db
            stem = name[:-4]
            (d / f"{stem}.caption.txt").write_text(cap + "\n", encoding="utf-8")
            (d / f"{stem}.lyrics.txt").write_text("[Instrumental]\n", encoding="utf-8")
            (d / f"{stem}.json").write_text(json.dumps({**meta, "measured": measured}, indent=1), encoding="utf-8")
            samples.append(meta)
        return samples

    ds_meta = {"name": a.trigger, "custom_tag": "", "tag_position": "prepend", "genre_ratio": 0,
               "note": "the trigger tag is already inside every caption, so custom_tag stays empty"}
    samples = write(tr, out / "clips")
    (out / "clips" / "dataset.json").write_text(json.dumps({"metadata": ds_meta, "samples": samples}, indent=1), encoding="utf-8")
    hs = write(ho, out / "holdout")
    (out / "holdout" / "holdout.json").write_text(json.dumps({"metadata": ds_meta, "samples": hs}, indent=1), encoding="utf-8")
    report = {"works": len(works), "usable_works": len(usable), "candidates": sum(len(v) for v in cand.values()),
              "train_clips": len(samples), "train_works": len({r["work"] for r in tr}), "holdout_works": hold_works,
              "keys_ok_train": int(sum(r["key_ok"] for r in tr)), "centroid_cuts_hz": list(cuts), "seed": a.seed}
    (out / "selection_report.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    print(json.dumps(report, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
