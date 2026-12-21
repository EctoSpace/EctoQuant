#!/usr/bin/env python3
"""Step 1a: scan long source recordings for beat-aligned candidate clips and measure tempo and key.

The sources are long DJ mixes, so nothing is loaded whole. For each source the script decodes fixed windows with
ffmpeg, fits a kick grid, picks a clip that starts on an estimated bar line and lasts a whole number of bars
(30 to 45 seconds), and measures BPM and key on that clip. Every number in the output is measured; windows
where the measurement is not trustworthy are kept in the report with a reject reason and never written as clips.

All paths come from arguments. Audio and results go to the output folder, which must be outside any git repo.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

SR_SRC = 44100  # decode rate (matches the sources, keeps the clips at native quality)
SR_AN = 22050  # analysis rate (mono)
AUDIO_EXT = {".mp3", ".wav", ".flac", ".m4a", ".ogg", ".aif", ".aiff"}

# Key profiles: Krumhansl-Kessler (primary) and Temperley (cross-check). Index 0 is the tonic.
KK_MAJ = [6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88]
KK_MIN = [6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17]
TP_MAJ = [5.0, 2.0, 3.5, 2.0, 4.5, 4.0, 2.0, 4.5, 2.0, 3.5, 1.5, 4.0]
TP_MIN = [5.0, 2.0, 3.5, 4.5, 2.0, 4.0, 2.0, 4.5, 3.5, 2.0, 1.5, 4.0]
MAJ_NAMES = ["C", "Db", "D", "Eb", "E", "F", "F#", "G", "Ab", "A", "Bb", "B"]
MIN_NAMES = ["C", "C#", "D", "Eb", "E", "F", "F#", "G", "G#", "A", "Bb", "B"]


def probe_duration(ffprobe: str, path: Path) -> float:
    out = subprocess.run([ffprobe, "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", str(path)],
                         capture_output=True, text=True, check=True).stdout.strip()
    return float(out)


def decode_window(ffmpeg: str, path: Path, t0: float, dur: float) -> np.ndarray:
    """Decode [t0, t0 + dur) to float32 stereo at SR_SRC. Returns [n, 2]. MP3 seeking is approximate, which is
    fine because the grid fit and the cut both use this same decoded buffer."""
    cmd = [ffmpeg, "-v", "error", "-ss", f"{t0:.3f}", "-t", f"{dur:.3f}", "-i", str(path), "-ac", "2", "-ar", str(SR_SRC),
           "-f", "f32le", "-"]
    raw = subprocess.run(cmd, capture_output=True, check=True).stdout
    return np.frombuffer(raw, dtype=np.float32).reshape(-1, 2)


def kick_novelty(y: np.ndarray, sr: int, hop: int = 64, frame: int = 256) -> tuple[np.ndarray, float]:
    """Fast-attack novelty of the band below 150 Hz (the kick drum). Returns (novelty, frames per second)."""
    import librosa
    from scipy import signal

    sos = signal.butter(4, 150.0, btype="low", fs=sr, output="sos")
    yl = signal.sosfiltfilt(sos, y).astype(np.float32)
    rms = librosa.feature.rms(y=yl, frame_length=frame, hop_length=hop, center=True)[0]
    lag = 3
    nov = np.zeros_like(rms)
    nov[lag:] = np.maximum(0.0, rms[lag:] - rms[:-lag])
    return nov, sr / hop


def kick_period_acf(nov: np.ndarray, fps: float, bpm_lo: float, bpm_hi: float):
    """Kick period from the autocorrelation of the kick novelty: the shortest lag in range whose peak reaches
    80 percent of the strongest peak. Returns (period seconds, peak value) or None."""
    from scipy import signal

    x = nov - nov.mean()
    n = len(x)
    f = np.fft.rfft(x, 2 * n)
    acf = np.fft.irfft(f * np.conj(f))[:n]
    if acf[0] <= 0:
        return None
    acf = acf / acf[0]
    lo, hi = int(fps * 60.0 / bpm_hi), int(fps * 60.0 / bpm_lo)
    seg = acf[lo:hi + 1]
    peaks, _ = signal.find_peaks(seg)
    if len(peaks) == 0:
        return None
    best = float(seg[peaks].max())
    if best <= 0.05:
        return None
    for p in peaks:
        if seg[p] >= 0.8 * best:
            return (lo + int(p)) / fps, float(seg[p])
    return None


def comb_fit(nov: np.ndarray, fps: float, p0: float, span: float = 0.015, steps: int = 301) -> tuple[float, float]:
    """Search period (p0 +- span) and phase for the comb that collects the most kick novelty."""
    from scipy import ndimage

    sm = ndimage.maximum_filter1d(nov, 3)
    n = len(sm)
    best = (-1.0, p0, 0.0)
    for p in p0 * np.linspace(1.0 - span, 1.0 + span, steps):
        nb = int((n / fps - p) / p)
        phis = np.arange(0.0, p, 1.0 / fps)
        idx = np.rint((phis[:, None] + np.arange(nb)[None, :] * p) * fps).astype(np.int64)
        sc = sm[np.clip(idx, 0, n - 1)].sum(axis=1)
        j = int(sc.argmax())
        if sc[j] > best[0]:
            best = (float(sc[j]), float(p), float(phis[j]))
    return best[1], best[2]


def refine_grid(nov: np.ndarray, fps: float, p: float, phi: float, tol: float = 0.025) -> dict:
    """Least-squares line through the kick onsets nearest each comb tooth. Gives the precise period and phase,
    the timing residual (grid stability) and which beats actually carry a kick."""
    n = len(nov)
    nb = int((n / fps - phi) / p)
    ks = np.arange(nb)
    w = int(round(tol * fps))
    tk = np.zeros(nb)
    sal = np.zeros(nb)
    for i, t in enumerate(phi + ks * p):
        c = int(round(t * fps))
        a, b = max(0, c - w), min(n, c + w + 1)
        j = a + int(np.argmax(nov[a:b]))
        d = 0.0
        if 0 < j < n - 1:
            y0, y1, y2 = nov[j - 1], nov[j], nov[j + 1]
            den = y0 - 2 * y1 + y2
            if den < 0:
                d = 0.5 * (y0 - y2) / den
        tk[i] = (j + d) / fps
        sal[i] = nov[j]
    ref = float(np.percentile(sal, 75))
    present = sal >= 0.3 * ref if ref > 0 else np.zeros(nb, dtype=bool)
    if present.sum() < 16:
        return {"ok": False}
    use = present.copy()
    for _ in range(2):
        slope, icpt = np.polyfit(ks[use], tk[use], 1)
        res = tk - (icpt + slope * ks)
        use = present & (np.abs(res) < 0.015)
        if use.sum() < 16:
            return {"ok": False}
    slope, icpt = np.polyfit(ks[use], tk[use], 1)
    res = tk - (icpt + slope * ks)
    half = nb // 2
    drift = None
    if use[:half].sum() >= 12 and use[half:].sum() >= 12:
        s1 = np.polyfit(ks[:half][use[:half]], tk[:half][use[:half]], 1)[0]
        s2 = np.polyfit(ks[half:][use[half:]], tk[half:][use[half:]], 1)[0]
        drift = float(abs(s1 - s2) / slope)
    return {"ok": True, "period": float(slope), "phase": float(icpt), "resid_ms": float(1000 * np.std(res[use])),
            "present": present, "sal": sal, "ref": ref, "half_drift": drift, "nbeats": int(nb),
            "inlier_frac": float(use.sum() / max(1, present.sum()))}


def on_off(nov: np.ndarray, fps: float, p: float, phi: float) -> tuple[float, float]:
    """Mean kick novelty on the grid teeth and half a tooth off the grid."""
    from scipy import ndimage

    sm = ndimage.maximum_filter1d(nov, 5)
    n = len(sm)
    nb = int((n / fps - phi - p) / p)
    on = sm[np.clip(np.rint((phi + np.arange(nb) * p) * fps).astype(np.int64), 0, n - 1)].mean()
    off = sm[np.clip(np.rint((phi + (np.arange(nb) + 0.5) * p) * fps).astype(np.int64), 0, n - 1)].mean()
    return float(on), float(off)


RATIOS = (1 / 3, 1 / 2, 2 / 3, 3 / 4, 1.0, 4 / 3, 3 / 2, 2.0, 3.0)


def tooth_fill(nov: np.ndarray, fps: float, p: float, phi: float, kref: float, tol: float = 0.012) -> float:
    """Fraction of grid teeth that carry a strong low-band onset (at least half of the typical kick level)."""
    from scipy import ndimage

    sm = ndimage.maximum_filter1d(nov, 2 * int(round(tol * fps)) + 1)
    n = len(sm)
    nb = int((n / fps - phi) / p)
    s = sm[np.clip(np.rint((phi + np.arange(nb) * p) * fps).astype(np.int64), 0, n - 1)]
    return float(np.mean(s >= 0.5 * kref))


def pick_kick_period(nov: np.ndarray, fps: float, p_acf: float, bpm_lo: float, bpm_hi: float):
    """The autocorrelation peak can sit on a multiple or a fraction of the kick period, so test the simple
    ratios. The kick period is the shortest period whose grid teeth are (nearly) all strong onsets: a faster
    grid has empty or weaker teeth, a slower grid skips kicks but is not the shortest. The reference level for
    a strong onset is the 95th percentile of the local novelty peaks, the same for every hypothesis.
    Returns (period, phase, fill, list of (bpm, fill) for all hypotheses)."""
    from scipy import signal

    pk, _ = signal.find_peaks(nov)
    if len(pk) < 16:
        return None
    kref = float(np.percentile(nov[pk], 95))
    cands = []
    for r in RATIOS:
        p0 = p_acf * r
        if not bpm_lo <= 60.0 / p0 <= bpm_hi:
            continue
        p, phi = comb_fit(nov, fps, p0, span=0.01, steps=201)
        cands.append((tooth_fill(nov, fps, p, phi, kref), p, phi))
    if not cands:
        return None
    best = max(c[0] for c in cands)
    good = sorted((c for c in cands if c[0] >= 0.85 * best), key=lambda c: c[1])
    f, p, phi = good[0]
    return p, phi, f, [(round(60.0 / c[1], 2), round(c[0], 3)) for c in sorted(cands, key=lambda c: c[1])]


def beat_features(y: np.ndarray, sr: int, p: float, phi: float, nb: int) -> np.ndarray:
    """Per-beat mean log-mel spectrum, z-scored per band. Shape [nb, 64]."""
    import librosa

    hop = 512
    S = librosa.power_to_db(librosa.feature.melspectrogram(y=y, sr=sr, n_fft=2048, hop_length=hop, n_mels=64), ref=np.max)
    edges = np.clip(np.rint((phi + np.arange(nb + 1) * p) * sr / hop).astype(np.int64), 0, S.shape[1])
    F = np.zeros((nb, S.shape[0]))
    for k in range(nb):
        a, b = edges[k], max(edges[k] + 1, edges[k + 1])
        F[k] = S[:, a:b].mean(axis=1)
    return (F - F.mean(axis=0)) / (F.std(axis=0) + 1e-6)


def boundary_novelty(F: np.ndarray, L: int) -> np.ndarray:
    """Cosine distance between the mean of the L beats after and the L beats before each beat boundary."""
    nb = len(F)
    out = np.full(nb, np.nan)
    c = np.vstack([np.zeros((1, F.shape[1])), np.cumsum(F, axis=0)])
    for k in range(L, nb - L + 1):
        a = (c[k + L] - c[k]) / L
        b = (c[k] - c[k - L]) / L
        out[k] = 1.0 - float(a @ b) / (float(np.linalg.norm(a) * np.linalg.norm(b)) + 1e-9)
    return out


def key_from_chroma(ch: np.ndarray) -> dict:
    """Correlate a 12-bin chroma vector (index 0 = C) with the 24 rotated key profiles."""
    def scores(maj, mn):
        out = []
        for tonic in range(12):
            out.append((float(np.corrcoef(ch, np.roll(maj, tonic))[0, 1]), tonic, "major"))
            out.append((float(np.corrcoef(ch, np.roll(mn, tonic))[0, 1]), tonic, "minor"))
        return sorted(out, reverse=True)

    def name(t, m):
        return f"{(MAJ_NAMES if m == 'major' else MIN_NAMES)[t]} {m}"

    kk, tp = scores(KK_MAJ, KK_MIN), scores(TP_MAJ, TP_MIN)
    return {"key": name(kk[0][1], kk[0][2]), "corr": kk[0][0], "margin": kk[0][0] - kk[1][0],
            "runner_up": name(kk[1][1], kk[1][2]), "key_temperley": name(tp[0][1], tp[0][2])}


def measure_key(yc: np.ndarray, sr: int) -> dict:
    """Key of a clip: harmonic part, tuning estimate (DJ pitch moves tracks off A440), CQT chroma, key profiles.
    Also measured on each half so a blend between two tracks shows up as a disagreement."""
    import librosa

    # Harmonic part with a short time kernel (9 frames, about 0.2 s): the default 31-frame kernel treats short
    # chord stabs as non-harmonic and removes them, and stabs carry most of the harmony in house music.
    yh = librosa.effects.harmonic(yc, margin=1.0, kernel_size=(9, 31))
    tuning = float(librosa.estimate_tuning(y=yh, sr=sr))
    # CQT from E3 up: the kick (fundamental and pitch sweep) and the sub bass sit below and would swamp the pitch
    # classes with a pitch that does not follow the key. Power spectrum, folded to 12 pitch classes, index 0 = C.
    # estimate_tuning returns fractions of a semitone, cqt wants fractions of one of its own bins.
    fmin, bpo, n_oct = librosa.note_to_hz("E3"), 36, 5
    Q = np.abs(librosa.cqt(yh, sr=sr, hop_length=512, fmin=fmin, n_bins=bpo * n_oct, bins_per_octave=bpo,
                           tuning=tuning * bpo / 12.0)) ** 2
    C = librosa.filters.cq_to_chroma(Q.shape[0], bins_per_octave=bpo, n_chroma=12, fmin=fmin) @ Q
    full = key_from_chroma(C.sum(axis=1))
    h = C.shape[1] // 2
    k1, k2 = key_from_chroma(C[:, :h].sum(axis=1)), key_from_chroma(C[:, h:].sum(axis=1))
    full.update({"tuning_cents": 100.0 * tuning, "key_first_half": k1["key"], "key_second_half": k2["key"],
                 "harmonic_ratio": float(np.sum(yh ** 2) / (np.sum(yc ** 2) + 1e-12))})
    return full


def choose_bars(period: float, lo: float, hi: float):
    for bars in (16, 20, 24, 12, 8, 32):
        d = bars * 4 * period
        if lo <= d <= hi:
            return bars
    return None


def analyze_window(task: dict) -> dict:
    """Worker: one window of one source. Returns a record; writes a candidate WAV when the window passes."""
    import librosa
    import soundfile as sf
    from scipy import signal

    src, t0 = Path(task["src"]), task["t0"]
    rec = {"source": src.name, "window_start_s": t0, "ok": False}
    try:
        st = decode_window(task["ffmpeg"], src, t0, task["window"])
    except subprocess.CalledProcessError as e:
        rec["reject"] = f"decode failed: {e.stderr.decode(errors='replace')[:120]}"
        return rec
    if len(st) < SR_SRC * (task["window"] - 2):
        rec["reject"] = "window shorter than requested (end of file)"
        return rec
    y = signal.resample_poly(st.mean(axis=1), 1, SR_SRC // SR_AN).astype(np.float32)

    # ---- tempo: kick grid (primary) plus two librosa estimates (cross-check) --------------------------------
    nov, fps = kick_novelty(y, SR_AN)
    acf = kick_period_acf(nov, fps, task["bpm_lo"], task["bpm_hi"])
    if acf is None:
        rec["reject"] = "no periodic kick found"
        return rec
    pk = pick_kick_period(nov, fps, acf[0], task["bpm_lo"], task["bpm_hi"])
    if pk is None:
        rec["reject"] = "no kick period in the BPM range"
        return rec
    p, phi, fill, hyps = pk
    g = refine_grid(nov, fps, p, phi)
    if not g["ok"]:
        rec["reject"] = "too few kick onsets for a grid fit"
        return rec
    p, phi = g["period"], g["phase"]
    on, off = on_off(nov, fps, p, phi)
    # Cross-check: librosa's beat tracker on the full-band onset envelope (independent of the kick grid). Its
    # tempo is the slope of a line through the tracked beats, which is not quantized to the frame rate.
    oenv = librosa.onset.onset_strength(y=y, sr=SR_AN, hop_length=512)
    bpm_lr_acf = float(np.atleast_1d(librosa.feature.tempo(onset_envelope=oenv, sr=SR_AN, hop_length=512))[0])
    _, beats = librosa.beat.beat_track(onset_envelope=oenv, sr=SR_AN, hop_length=512, units="time")
    bpm_lr_beats = float(60.0 / np.polyfit(np.arange(len(beats)), beats, 1)[0]) if len(beats) > 8 else 0.0
    bpm = 60.0 / p
    rec.update({"bpm": bpm, "bpm_librosa_tempo": bpm_lr_acf, "bpm_librosa_beats": bpm_lr_beats,
                "grid_resid_ms": g["resid_ms"], "grid_half_drift": g["half_drift"], "grid_inlier_frac": g["inlier_frac"],
                "acf_peak": acf[1], "offbeat_ratio": float(off / on) if on > 0 else 1.0,
                "grid_fill": fill, "tempo_hypotheses": hyps, "window_kick_presence": float(g["present"].mean())})
    rec["bpm_estimators_agree"] = bool(bpm_lr_beats > 0 and abs(bpm_lr_beats / bpm - 1.0) < 0.01)

    bars = choose_bars(p, task["min_len"], task["max_len"])
    if bars is None:
        rec["reject"] = f"no whole-bar length fits {task['min_len']} to {task['max_len']} s at {bpm:.2f} BPM"
        return rec
    nbeat_clip = bars * 4

    # ---- bar phase and phrase start (heuristics on per-beat spectra) ---------------------------------------
    nb = g["nbeats"] - 1
    F = beat_features(y, SR_AN, p, phi, nb)
    n4, n16 = boundary_novelty(F, 4), boundary_novelty(F, 16)
    by_phase = np.array([np.nanmean(n4[r::4]) for r in range(4)])
    r_star = int(np.argmax(by_phase))
    srt = np.sort(by_phase)
    rec["bar_phase_confidence"] = float((srt[-1] - srt[-2]) / (srt[-1] + 1e-9))
    starts = [k for k in range(r_star, nb - nbeat_clip) if k % 4 == r_star and k >= 16 and not np.isnan(n16[k])]
    if not starts:
        rec["reject"] = "window too short for a clip after the grid fit"
        return rec
    k0 = max(starts, key=lambda k: n16[k])
    rec["phrase_novelty"] = float(n16[k0])

    pre = task["preroll_ms"] / 1000.0
    t_start = phi + k0 * p - pre
    dur = nbeat_clip * p
    a = int(round(t_start * SR_SRC))
    b = a + int(round(dur * SR_SRC))
    if a < 0 or b > len(st):
        rec["reject"] = "clip falls outside the decoded window"
        return rec
    clip = np.clip(st[a:b].astype(np.float64), -1.0, 1.0)
    rec["decode_overs"] = int(np.sum(np.abs(st[a:b]) > 1.0))
    fi, fo = int(0.004 * SR_SRC), int(0.008 * SR_SRC)
    clip[:fi] *= np.linspace(0.0, 1.0, fi)[:, None]
    clip[-fo:] *= np.linspace(1.0, 0.0, fo)[:, None]

    # ---- clip level checks ---------------------------------------------------------------------------------
    yc = y[int(round(t_start * SR_AN)): int(round((t_start + dur) * SR_AN))]
    rms_db = float(20 * np.log10(np.sqrt(np.mean(yc ** 2)) + 1e-9))
    fr = librosa.feature.rms(y=yc, frame_length=SR_AN, hop_length=SR_AN // 2, center=False)[0]
    min_db = float(20 * np.log10(fr.min() + 1e-9))
    pres = g["present"][k0:k0 + nbeat_clip]
    P = np.abs(librosa.stft(yc, n_fft=4096, hop_length=1024)) ** 2
    freqs = librosa.fft_frequencies(sr=SR_AN, n_fft=4096)
    spec = P.sum(axis=1)
    rec.update({"bars": bars, "beats": nbeat_clip, "duration_s": dur, "clip_start_in_window_s": t_start,
                "source_start_s_approx": t0 + t_start, "rms_dbfs": rms_db, "min_1s_rms_dbfs": min_db,
                "kick_presence": float(pres.mean()),
                "sub_ratio": float(spec[freqs < 100].sum() / (spec.sum() + 1e-12)),
                "centroid_hz": float((spec * freqs).sum() / (spec.sum() + 1e-12)),
                "air_ratio": float(spec[freqs > 6000].sum() / (spec.sum() + 1e-12))})
    rec.update(measure_key(yc, SR_AN))

    name = f"{src.stem}_{int(round(t0 + t_start)):05d}s"
    rec["clip"] = name + ".wav"
    out = Path(task["cand_dir"]) / rec["clip"]
    sf.write(str(out), clip.astype(np.float32), SR_SRC, subtype="PCM_16")
    rec["ok"] = True
    return rec


def _chain(*its):
    for it in its:
        yield from it


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", required=True, help="folder with the long source recordings")
    ap.add_argument("--out", required=True, help="private working folder (outside any git repo)")
    ap.add_argument("--spacing", type=float, default=240.0, help="seconds between window starts")
    ap.add_argument("--margin", type=float, default=300.0, help="seconds skipped at the start and end of each source")
    ap.add_argument("--window", type=float, default=100.0, help="decoded window length in seconds")
    ap.add_argument("--min-len", type=float, default=30.5)
    ap.add_argument("--max-len", type=float, default=44.5)
    ap.add_argument("--bpm-lo", type=float, default=60.0)
    ap.add_argument("--bpm-hi", type=float, default=200.0)
    ap.add_argument("--preroll-ms", type=float, default=12.0, help="cut this long before the kick onset")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--ffmpeg", default="ffmpeg")
    ap.add_argument("--ffprobe", default="ffprobe")
    ap.add_argument("--limit", type=int, default=0, help="only the first N windows (for a quick test)")
    a = ap.parse_args()

    src, out = Path(a.src), Path(a.out)
    cand = out / "candidates"
    cand.mkdir(parents=True, exist_ok=True)
    files = sorted(f for f in src.iterdir() if f.suffix.lower() in AUDIO_EXT)
    tasks, sources = [], []
    for f in files:
        d = probe_duration(a.ffprobe, f)
        starts = np.arange(a.margin, d - a.margin - a.window, a.spacing)
        sources.append({"source": f.name, "duration_s": d, "windows": len(starts)})
        for t0 in starts:
            tasks.append({"src": str(f), "t0": float(t0), "window": a.window, "ffmpeg": a.ffmpeg, "cand_dir": str(cand),
                          "min_len": a.min_len, "max_len": a.max_len, "bpm_lo": a.bpm_lo, "bpm_hi": a.bpm_hi,
                          "preroll_ms": a.preroll_ms})
    if a.limit:
        tasks = tasks[:: max(1, len(tasks) // a.limit)][: a.limit]
    print(f"{len(files)} sources, {len(tasks)} windows, {a.workers} workers", flush=True)
    t = time.time()
    recs = []
    # The first window runs in this process so the numba caches exist before the workers start (several workers
    # compiling the same cache at once crashed the pool on a cold start).
    first = [analyze_window(tasks[0])]
    ex = ProcessPoolExecutor(max_workers=a.workers) if a.workers > 1 else None
    rest = ex.map(analyze_window, tasks[1:], chunksize=1) if ex else map(analyze_window, tasks[1:])
    for i, r in enumerate(_chain(first, rest)):
        recs.append(r)
        if (i + 1) % 20 == 0 or i + 1 == len(tasks):
            print(f"  {i + 1}/{len(tasks)} windows, {sum(x['ok'] for x in recs)} clips, {time.time() - t:.0f} s", flush=True)
    if ex:
        ex.shutdown()
    result = {"args": {k: v for k, v in vars(a).items() if k not in ("src", "out")}, "sources": sources, "windows": recs}
    (out / "scan.json").write_text(json.dumps(result, indent=1), encoding="utf-8")
    ok = [r for r in recs if r["ok"]]
    print(f"wrote {len(ok)} candidate clips and scan.json ({len(recs) - len(ok)} windows rejected)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
