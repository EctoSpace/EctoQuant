#!/usr/bin/env python3
"""Select training clips and holdouts from the scan, write them with captions, lyrics files and a dataset JSON.

Inputs (all inside the private working folder given by --out): scan.json and candidates/ from prep_scan.py,
vocals.json from prep_vocals.py. Outputs: clips/ (training audio plus .caption.txt, .lyrics.txt, .json sidecars and
dataset.json), holdout/ (same layout, never used for training), flagged_vocals.json (clips that look like they have
vocals, for a human to confirm lyrics) and selection_report.json.

Every number in a caption is a measurement from prep_scan.py. A clip only gets a key in its caption when the key
measurement passes all key gates; otherwise the key is left out (ACE-Step then sees "keyscale: N/A"). The gates are
fixed numbers set before looking at which clips pass. Nothing here is specific to one machine.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np


def tempo_gates(r: dict, a) -> list[str]:
    f = []
    if not r["bpm_estimators_agree"]:
        f.append("bpm_estimators_disagree")
    if r["grid_resid_ms"] > a.max_resid_ms:
        f.append("grid_residual")
    if r["grid_half_drift"] is None or abs(r["grid_half_drift"]) > a.max_drift:
        f.append("tempo_drift")
    if r["kick_presence"] < a.min_kick:
        f.append("kick_gaps")
    if r["min_1s_rms_dbfs"] < r["rms_dbfs"] - a.max_dip_db:
        f.append("level_dip")
    return f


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


def spread_pick(items: list[dict], n: int, taken: list[dict]) -> list[dict]:
    """Greedy farthest-point choice along the mix timeline, so the picks cover the whole mix."""
    out = []
    pool = list(items)
    while pool and len(out) < n:
        ref = [x["source_start_s_approx"] for x in taken + out]
        if not ref:
            mid = np.median([x["source_start_s_approx"] for x in pool])
            best = min(pool, key=lambda x: (abs(x["source_start_s_approx"] - mid), x["clip"]))
        else:
            best = max(pool, key=lambda x: (min(abs(x["source_start_s_approx"] - t) for t in ref), x["clip"]))
        out.append(best)
        pool.remove(best)
    return out


def tercile(v: float, cuts: tuple[float, float]) -> int:
    return 0 if v < cuts[0] else (1 if v < cuts[1] else 2)


# Fields a --caption template can use. Each comes from a prep_scan.py measurement; texture and key are empty when the
# measurement does not support them, and empty items are dropped from the finished caption.
CAPTION_FIELDS = ("trigger", "low_end", "tone", "texture", "bpm", "key")
DEFAULT_CAPTION = "{trigger}, {low_end}, {tone}, {texture}, instrumental, {bpm} BPM, {key}"


def caption_fields(r: dict, a, cuts: dict) -> dict:
    # Harmonic energy alone does not prove chords (a sustained bass raises it too), so the melodic label also
    # needs a key that passed every key gate.
    h = tercile(r["harmonic_ratio"], cuts["harmonic_ratio"])
    texture = "drum-driven groove" if h == 0 else ("melodic, chord-rich" if h == 2 and r["key_ok"] else "")
    return {"trigger": a.trigger,
            "low_end": ("light low end", "solid bassline", "heavy sub bass")[tercile(r["sub_ratio"], cuts["sub_ratio"])],
            "tone": ("dark, warm tone", "balanced tone", "bright, crisp top end")[tercile(r["centroid_hz"], cuts["centroid_hz"])],
            "texture": texture, "bpm": str(int(round(r["bpm"]))), "key": r["key"] if r["key_ok"] else ""}


def caption_for(r: dict, a, cuts: dict) -> str:
    text = a.caption.format(**caption_fields(r, a, cuts))
    parts = [p.strip() for p in text.split(",")]
    return ", ".join(p for p in parts if p)


def write_clip(r: dict, src_dir: Path, dst_dir: Path, a, cuts: dict) -> dict:
    import soundfile as sf

    wav, sr = sf.read(str(src_dir / r["clip"]), dtype="float32", always_2d=True)
    rms_db = 20 * np.log10(np.sqrt(np.mean(wav.mean(axis=1) ** 2)) + 1e-9)
    peak_db = 20 * np.log10(np.max(np.abs(wav)) + 1e-9)
    gain_db = float(np.clip(a.target_rms_db - rms_db, -6.0, max(0.0, -0.2 - peak_db)))
    sf.write(str(dst_dir / r["clip"]), wav * 10 ** (gain_db / 20), sr, subtype="PCM_16")
    stem = r["clip"][:-4]
    cap = caption_for(r, a, cuts)
    meta = {"filename": r["clip"], "audio_path": r["clip"], "caption": cap, "lyrics": "[Instrumental]", "genre": a.genre,
            "bpm": int(round(r["bpm"])), "keyscale": r["key"] if r["key_ok"] else "", "timesignature": "4",
            "duration": int(round(r["duration_s"])), "is_instrumental": True, "language": "unknown", "custom_tag": ""}
    measured = {k: r[k] for k in ("source", "source_start_s_approx", "bpm", "bpm_librosa_beats", "grid_resid_ms", "bars",
                                  "duration_s", "key", "corr", "margin", "key_temperley", "key_first_half",
                                  "key_second_half", "tuning_cents", "kick_presence", "sub_ratio", "centroid_hz",
                                  "harmonic_ratio", "vocal_rel_db", "vocal_active_frac", "key_ok")}
    measured["gain_db_applied"] = gain_db
    (dst_dir / f"{stem}.caption.txt").write_text(cap + "\n", encoding="utf-8")
    (dst_dir / f"{stem}.lyrics.txt").write_text("[Instrumental]\n", encoding="utf-8")
    (dst_dir / f"{stem}.json").write_text(json.dumps({**meta, "measured": measured}, indent=1), encoding="utf-8")
    return meta


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True, help="private working folder with scan.json, vocals.json, candidates/")
    ap.add_argument("--trigger", required=True)
    ap.add_argument("--caption", default=DEFAULT_CAPTION,
                    help="caption template; fields: " + ", ".join("{" + f + "}" for f in CAPTION_FIELDS)
                    + '. Add your own style words, for example "{trigger}, solo piano, {tone}, instrumental, {bpm} BPM, {key}"')
    ap.add_argument("--genre", default="", help="genre field of each clip's JSON sidecar (empty by default)")
    ap.add_argument("--per-source", type=int, default=8, help="training clips per source recording")
    ap.add_argument("--holdout", type=int, default=2)
    ap.add_argument("--holdout-guard", type=float, default=420.0, help="seconds kept free around each holdout in its mix")
    ap.add_argument("--allow-no-key", action="store_true", help="fill up with clips whose key is not confident")
    ap.add_argument("--max-resid-ms", type=float, default=10.0)
    ap.add_argument("--max-drift", type=float, default=0.0005, help="relative tempo change between clip halves")
    ap.add_argument("--min-kick", type=float, default=0.9)
    ap.add_argument("--max-dip-db", type=float, default=12.0)
    ap.add_argument("--min-corr", type=float, default=0.65)
    ap.add_argument("--min-margin", type=float, default=0.10)
    ap.add_argument("--max-tuning", type=float, default=35.0)
    ap.add_argument("--max-vocal-db", type=float, default=-25.0, help="vocal stem level relative to the mix")
    ap.add_argument("--max-vocal-active", type=float, default=0.10)
    ap.add_argument("--target-rms-db", type=float, default=-16.0)
    ap.add_argument("--dry-run", action="store_true", help="print the counts, write nothing")
    a = ap.parse_args()
    try:
        a.caption.format(**{f: "" for f in CAPTION_FIELDS})
    except (KeyError, IndexError, ValueError) as e:
        ap.error(f"--caption: unknown or malformed field {e}; use {', '.join('{' + f + '}' for f in CAPTION_FIELDS)}")

    out = Path(a.out)
    scan = json.loads((out / "scan.json").read_text(encoding="utf-8"))
    voc = json.loads((out / "vocals.json").read_text(encoding="utf-8"))
    recs = [r for r in scan["windows"] if r["ok"]]
    fails = Counter()
    for r in recs:
        v = voc.get(r["clip"])
        r["vocal_rel_db"] = v["vocal_rel_db"] if v else None
        r["vocal_active_frac"] = v["vocal_active_frac"] if v else None
        r["tempo_fail"], r["key_fail"] = tempo_gates(r, a), key_gates(r, a)
        r["key_ok"] = not r["key_fail"]
        r["vocal_flag"] = v is None or v["vocal_rel_db"] > a.max_vocal_db or v["vocal_active_frac"] > a.max_vocal_active
        fails.update(r["tempo_fail"] + r["key_fail"] + (["vocals_or_unmeasured"] if r["vocal_flag"] else []))
    usable = [r for r in recs if not r["tempo_fail"]]
    inst = [r for r in usable if not r["vocal_flag"]]
    tier_a = [r for r in inst if r["key_ok"]]
    tier_b = [r for r in inst if not r["key_ok"]]
    flagged = [r for r in usable if r["vocal_flag"]]
    cuts = {k: tuple(np.percentile([r[k] for r in usable], [33.3, 66.7])) for k in ("sub_ratio", "centroid_hz", "harmonic_ratio")}

    sources = sorted({r["source"] for r in recs})
    # Holdouts come first, from the sources with the most confident clips, nearest the middle of the mix.
    by_src = {s: [r for r in tier_a if r["source"] == s] for s in sources}
    hold = []
    for s in sorted(sources, key=lambda s: (-len(by_src[s]), s))[: a.holdout]:
        hold += spread_pick(by_src[s], 1, [])
    def clear_of_holdouts(r: dict) -> bool:
        # A training clip closer than the guard to a holdout could come from the same track of the mix.
        return all(h["source"] != r["source"] or abs(h["source_start_s_approx"] - r["source_start_s_approx"]) >= a.holdout_guard
                   for h in hold)

    train = []
    for s in sources:
        pick = spread_pick([r for r in by_src[s] if clear_of_holdouts(r)], a.per_source, [h for h in hold if h["source"] == s])
        if a.allow_no_key and len(pick) < a.per_source:
            pick += spread_pick([r for r in tier_b if r["source"] == s and clear_of_holdouts(r)], a.per_source - len(pick), pick)
        train += pick

    print(f"{len(scan['windows'])} windows scanned, {len(recs)} candidate clips")
    print(f"gate failures (a clip can fail several): {dict(sorted(fails.items()))}")
    print(f"tempo and level gates passed: {len(usable)}; of those instrumental: {len(inst)}, vocal-flagged: {len(flagged)}")
    print(f"instrumental with confident key: {len(tier_a)}; instrumental without confident key: {len(tier_b)}")
    print("source               cands tempo_ok instr key_ok train")
    for s in sources:
        print(f"{s[:20]:20s} {sum(r['source'] == s for r in recs):5d} {sum(r['source'] == s for r in usable):8d}"
              f" {sum(r['source'] == s for r in inst):5d} {len(by_src[s]):6d} {sum(r['source'] == s for r in train):5d}")
    bpms = np.array([r["bpm"] for r in train])
    keys = Counter(r["key"] if r["key_ok"] else "(no confident key)" for r in train)
    if len(train):
        print(f"selected {len(train)} training clips and {len(hold)} holdouts")
        print(f"BPM min/median/max: {bpms.min():.2f} / {np.median(bpms):.2f} / {bpms.max():.2f}")
        print(f"keys: {dict(keys.most_common())}")
        nokey = [r for r in train if not r["key_ok"]]
        print(f"key gates failed by the {len(nokey)} training clips without a key (a clip can fail several): "
              f"{dict(Counter(g for r in nokey for g in r['key_fail']).most_common())}")
        print(f"training clips without a key that fail only the tuning gate: {sum(r['key_fail'] == ['between_keys_tuning'] for r in nokey)}; "
              f"with halves that disagree: {sum('key_halves_disagree' in r['key_fail'] for r in nokey)}; "
              f"with correlation under the floor: {sum('key_corr' in r['key_fail'] for r in nokey)}")
        print(f"vocal-flagged clips that pass the tempo gates: {len(flagged)}, of which with a confident key: {sum(r['key_ok'] for r in flagged)}")
        durs = np.array([r["duration_s"] for r in train])
        print(f"duration min/median/max: {durs.min():.1f} / {np.median(durs):.1f} / {durs.max():.1f} s, total {durs.sum() / 60:.1f} min")
    if a.dry_run:
        return 0

    clips, hdir = out / "clips", out / "holdout"
    for d in (clips, hdir):
        d.mkdir(exist_ok=True)
        for f in d.iterdir():
            if f.is_file():
                f.unlink()
    ds_meta = {"name": a.trigger, "custom_tag": "", "tag_position": "prepend", "genre_ratio": 0,
               "note": "the trigger tag is already inside every caption, so custom_tag stays empty"}
    samples = [write_clip(r, out / "candidates", clips, a, cuts) for r in sorted(train, key=lambda r: r["clip"])]
    (clips / "dataset.json").write_text(json.dumps({"metadata": ds_meta, "samples": samples}, indent=1), encoding="utf-8")
    hsamples = [write_clip(r, out / "candidates", hdir, a, cuts) for r in sorted(hold, key=lambda r: r["clip"])]
    (hdir / "holdout.json").write_text(json.dumps({"metadata": ds_meta, "samples": hsamples}, indent=1), encoding="utf-8")
    keep = ("clip", "source", "source_start_s_approx", "bpm", "key", "corr", "margin", "vocal_rel_db", "vocal_active_frac")
    (out / "flagged_vocals.json").write_text(json.dumps([{k: r[k] for k in keep} for r in flagged], indent=1), encoding="utf-8")
    report = {"gates": {k: v for k, v in vars(a).items() if k not in ("out", "dry_run")}, "gate_failures": dict(fails),
              "windows": len(scan["windows"]), "candidates": len(recs), "tempo_ok": len(usable), "instrumental": len(inst),
              "confident_key": len(tier_a), "vocal_flagged": len(flagged), "train": [r["clip"] for r in train],
              "holdout": [r["clip"] for r in hold], "keys": dict(keys), "descriptor_cuts": {k: list(v) for k, v in cuts.items()},
              "bpm": {"min": float(bpms.min()), "median": float(np.median(bpms)), "max": float(bpms.max())}}
    (out / "selection_report.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    print(f"wrote {len(samples)} clips to clips/, {len(hsamples)} to holdout/, plus dataset.json, flagged_vocals.json, selection_report.json")
    return 0


if __name__ == "__main__":
    sys.exit(main())
