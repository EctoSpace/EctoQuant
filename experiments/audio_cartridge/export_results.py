#!/usr/bin/env python3
"""Copy the numbers of the audio A/B into the repo, and nothing else.

The runs, clips, captions, adapters and generated tracks stay in the private working folder. This script reads
their result files and writes one JSON of plain numbers (no paths, no captions, no prompts, no clip indices) to
experiments/audio_cartridge/results/summary.json, which the docs and site/build_data.py read.

Run (one line):
python export_results.py --work-dir PRIVATE_FOLDER --probe-eval-train-n 16
"""
from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path

HERE = Path(__file__).resolve().parent
ARM_KEYS = ("arm", "lr", "seed", "strides", "rank", "trainable_params", "adapter_bytes", "adapter_mib", "optimizer_steps",
            "passes", "train_time_s", "s_per_step", "s_per_pass", "peak_alloc_gib", "peak_reserved_gib", "nonfinite_losses",
            "first_step_loss", "last_epoch_mean_loss", "evals", "params_changed", "param_delta_l2", "theta_abs_mean",
            "theta_abs_max")


def load(p: Path):
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def arm(d: dict, steps_per_epoch: int) -> dict:
    out = {k: d.get(k) for k in ARM_KEYS if k in d}
    sl = d.get("step_losses") or []
    out["epoch_mean_loss"] = [round(statistics.fmean(sl[i:i + steps_per_epoch]), 5) for i in range(0, len(sl), steps_per_epoch)]
    return out


def short(d: dict) -> dict:
    ev = {e["tag"]: e for e in d.get("evals", [])}
    return {"arm": d["arm"], "lr": d["lr"], "optimizer_steps": d["optimizer_steps"], "s_per_step": d["s_per_step"],
            "peak_alloc_gib": d["peak_alloc_gib"], "params_changed": d.get("params_changed"),
            "nonfinite_losses": d.get("nonfinite_losses"),
            "train_start": ev["start"]["train"], "train_end": ev["end"]["train"],
            "holdout_start": ev["start"]["holdout"], "holdout_end": ev["end"]["holdout"]}


def gen(m: dict) -> dict:
    files = m.get("files", [])
    secs = [f["seconds"] for f in files]
    return {"n_files": len(files), "prompts": len({f["file"].split("_seed")[0] for f in files}), "seeds": m.get("seeds"),
            "duration_s": m.get("duration"), "steps": m.get("steps"), "shift": m.get("shift"),
            "seconds_per_file_median": statistics.median(secs) if secs else None,
            "seconds_first_file": secs[0] if secs else None,
            "rms_min": min(f["rms"] for f in files) if files else None,
            "rms_max": max(f["rms"] for f in files) if files else None,
            "checks": m.get("checks") or None, "hook_calls_total": m.get("hook_calls_total")}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--work-dir", required=True, help="private folder holding runs/, probe/, smoke/, generated/, tensors/")
    ap.add_argument("--probe-eval-train-n", type=int, required=True, help="train clips in the probe and smoke eval loss")
    ap.add_argument("--full-eval-train-n", type=int, default=64)
    ap.add_argument("--out", default=str(HERE / "results" / "summary.json"))
    a = ap.parse_args()
    w = Path(a.work_dir)

    n_train = len(list((w / "tensors").glob("*.pt")))
    n_hold = len(list((w / "holdout_tensors").glob("*.pt")))
    L, C = load(w / "runs/lora/result.json"), load(w / "runs/cartridge/result.json")
    if not (L and C):
        raise SystemExit("runs/lora/result.json and runs/cartridge/result.json are required")
    steps_per_epoch = max(1, L["optimizer_steps"] // max(1, L.get("epochs_planned", 1)))
    probes = [short(load(p)) for p in sorted((w / "probe").glob("*/result.json"))]
    smoke = [short(load(w / f"smoke/ab_{k}/result.json")) for k in ("lora", "cartridge") if (w / f"smoke/ab_{k}/result.json").exists()]
    tp = load(HERE / "results" / "test_plate.json")

    out = {
        "what": "Audio A/B: LoRA rank 64 against the Butterfly plate on the attention linears of an audio diffusion model",
        "model": "ACE-Step 1.5 turbo DiT (2B), bf16, frozen",
        "train_clips": n_train, "holdout_clips": n_hold, "full_eval_train_n": a.full_eval_train_n,
        "probe_eval_train_n": a.probe_eval_train_n,
        "epochs": L.get("epochs_planned"), "steps_per_epoch": steps_per_epoch,
        "same_rng_both_arms": L.get("rng_log") == C.get("rng_log") and bool(L.get("rng_log")),
        "lora": arm(L, steps_per_epoch), "cartridge": arm(C, steps_per_epoch),
        "probe": probes, "smoke": smoke,
        "generation": {k: gen(m) for k in ("base", "lora", "cartridge") if (m := load(w / f"generated/manifest_{k}.json"))},
        "unit_test": None if not tp else {"passed": tp["passed"], "failed": tp["failed"], "devices": tp["devices"]},
    }
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")
    print(f"wrote {a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
