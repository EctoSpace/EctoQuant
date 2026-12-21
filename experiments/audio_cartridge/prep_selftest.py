#!/usr/bin/env python3
"""Self-test for the tempo and key measurements in prep_scan.py on synthetic audio with known answers.

Builds four-on-the-floor patterns (kick, offbeat hat, clap on 2 and 4, offbeat bass, chord stabs) at known tempos,
keys and detunings, runs the same functions the scan uses, and fails if a tempo is off by more than 0.05 BPM or a
key is wrong. This checks the measurement code, not the music: real mixes are harder than these patterns.
"""

from __future__ import annotations

import sys

import numpy as np

import prep_scan as ps

SR = ps.SR_AN
MAJOR, MINOR = [0, 2, 4, 5, 7, 9, 11], [0, 2, 3, 5, 7, 8, 10]


def synth(bpm: float, tonic: int, mode: str, cents: float, seconds: float, seed: int, offbeat_bass: bool) -> np.ndarray:
    rng = np.random.default_rng(seed)
    n = int(seconds * SR)
    y = np.zeros(n)
    beat = 60.0 / bpm
    a4 = 440.0 * 2 ** (cents / 1200.0)
    scale = MAJOR if mode == "major" else MINOR

    def hz(pc: int, octave: int) -> float:
        return a4 * 2 ** ((pc - 9) / 12.0 + (octave - 4))

    def add(sig: np.ndarray, t: float) -> None:
        i = int(round(t * SR))
        if i < n:
            m = min(len(sig), n - i)
            y[i:i + m] += sig[:m]

    tk = np.arange(int(0.25 * SR)) / SR
    kick = np.sin(2 * np.pi * (50 * tk + (110.0 / 30.0) * (1 - np.exp(-30 * tk)))) * np.exp(-12 * tk)
    hat = rng.standard_normal(int(0.05 * SR)) * np.exp(-80 * np.arange(int(0.05 * SR)) / SR) * 0.25
    clap = rng.standard_normal(int(0.12 * SR)) * np.exp(-35 * np.arange(int(0.12 * SR)) / SR) * 0.3
    # i i iv v in minor, I I IV V in major: one chord per bar, all notes inside the scale, tonic clearly stated
    # (a loop like i VI III VII is honestly ambiguous with its relative major and would not be a fair test)
    degs = [0, 0, 3, 4]
    start = 0.37  # arbitrary phase so the grid fit has to find it
    nbeats = int((seconds - start - 1.0) / beat)
    for k in range(nbeats):
        t = start + k * beat
        add(kick, t)
        add(hat, t + beat / 2)
        if k % 4 in (1, 3):
            add(clap, t)
        d = degs[(k // 4) % 4]
        root = (tonic + scale[d]) % 12
        tb = np.arange(int(0.2 * SR)) / SR
        bass = 0.5 * np.sin(2 * np.pi * hz(root, 2) * tb) * np.exp(-8 * tb) * np.minimum(1, tb / 0.004)
        add(bass, t + (beat / 2 if offbeat_bass else beat / 4))
        if k % 2 == 0:
            tc = np.arange(int(0.3 * SR)) / SR
            chord = sum(np.sign(np.sin(2 * np.pi * hz((tonic + scale[(d + j) % 7]) % 12, 4) * tc)) for j in (0, 2, 4))
            add(0.06 * chord * np.exp(-6 * tc), t + beat * 0.75)
    return (0.5 * y / np.max(np.abs(y))).astype(np.float32)


def main() -> int:
    cases = [(122.0, 9, "minor", 0.0, True), (124.5, 5, "minor", -30.0, True), (126.37, 0, "major", 25.0, False),
             (128.0, 7, "minor", 0.0, True), (130.2, 3, "major", -35.0, False), (118.75, 1, "minor", 40.0, True)]
    # Detune stays inside 40 cents: a track 50 cents off sits exactly between two keys and has no single right
    # answer (the scan flags such clips through tuning_cents instead of naming a key with confidence).
    rng = np.random.default_rng(0)
    cases += [(float(rng.uniform(116, 134)), int(rng.integers(12)), ("major", "minor")[i % 2], float(rng.uniform(-40, 40)),
               bool(i % 3)) for i in range(18)]
    bad = 0
    for i, (bpm, tonic, mode, cents, ob) in enumerate(cases):
        y = synth(bpm, tonic, mode, cents, 100.0, i, ob)
        nov, fps = ps.kick_novelty(y, SR)
        acf = ps.kick_period_acf(nov, fps, 60.0, 200.0)
        p, phi, _fill, _hyps = ps.pick_kick_period(nov, fps, acf[0], 60.0, 200.0)
        g = ps.refine_grid(nov, fps, p, phi)
        got_bpm = 60.0 / g["period"]
        phase_err_ms = 1000 * (((g["phase"] - 0.37) + g["period"] / 2) % g["period"] - g["period"] / 2)
        k = ps.measure_key(y[: 35 * SR], SR)
        want = f"{(ps.MAJ_NAMES if mode == 'major' else ps.MIN_NAMES)[tonic]} {mode}"
        ok = abs(got_bpm - bpm) <= 0.05 and k["key"] == want and abs(phase_err_ms) < 15
        bad += not ok
        print(f"{'ok  ' if ok else 'FAIL'} bpm want {bpm:7.2f} got {got_bpm:7.2f} (acf {60 / acf[0]:6.1f}) phase err {phase_err_ms:5.1f} ms resid {g['resid_ms']:.2f} ms"
              f" | key want {want:9s} got {k['key']:9s} corr {k['corr']:.2f} margin {k['margin']:.2f} temperley {k['key_temperley']:9s}"
              f" tuning want {cents:5.0f} got {k['tuning_cents']:5.0f} cents")
    print("self-test passed" if not bad else f"self-test FAILED on {bad} of {len(cases)} cases")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
