#!/usr/bin/env python3
"""Run the Step 3 grid in order, one GPU job at a time, skipping runs whose results file exists.

  base    the no-adapter evaluation
  sweep   every arm at its learning rates (seed 0, no anchor), full evaluation
  seeds   seeds 1 and 2 at each arm's chosen lr (no anchor)
  kl      anchor KL weight 1 at each arm's chosen lr (bfly also weight 4)

Chosen lr: for the LoRA arms the lr with the best dev exact match (ties: lower dev target NLL). For bfly the dev rule
picks 1e-2, which costs +68% WikiText perplexity, so bfly is fixed at 1e-3, its low-forgetting setting; this choice was
made after seeing the sweep and is reported as such.

  python3 -B experiments/dsl_cartridge/grid.py [--stages base,sweep,seeds,kl] [--epochs 2]
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
RESULTS = HERE / "results"
LRS = {"bfly": (3e-4, 1e-3, 3e-3, 1e-2), "lora1": (3e-4, 1e-3, 3e-3, 1e-2), "lora1d": (3e-4, 1e-3), "lora4": (3e-4, 1e-3, 3e-3)}
FIXED_LR = {"bfly": 1e-3}
SEED_ARMS = ("bfly", "lora1", "lora1d")


def tag(arm: str, lr: float, kl: float, seed: int) -> str:
    return f"{arm}_lr{lr:g}_kl{kl:g}_s{seed}"


def run(args: list[str], log: Path) -> None:
    t0 = time.time()
    with open(log, "w") as f:
        r = subprocess.run([sys.executable, "-B", str(HERE / "dsl_adapter.py")] + args, cwd=ROOT, stdout=f, stderr=subprocess.STDOUT)
    print(f"{' '.join(args)}: exit {r.returncode}, {time.time() - t0:.0f} s", flush=True)
    if r.returncode != 0:
        raise SystemExit(f"failed, see {log.relative_to(ROOT)}")


def chosen_lr(arm: str) -> float:
    if arm in FIXED_LR:
        return FIXED_LR[arm]
    cands = []
    for lr in LRS[arm]:
        r = json.loads((RESULTS / f"{tag(arm, lr, 0, 0)}.json").read_text())
        dev = r["skill"]["dev"]
        cands.append((-dev["exact"], dev["nll_per_tok"], lr))
    return sorted(cands)[0][2]


def train_args(arm: str, lr: float, kl: float, seed: int, epochs: int) -> list[str]:
    return ["train", "--arm", arm, "--lr", str(lr), "--kl", str(kl), "--seed", str(seed), "--epochs", str(epochs), "--tag", tag(arm, lr, kl, seed)]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stages", default="base,sweep,seeds,kl")
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--arms", default="bfly,lora1,lora1d,lora4")
    a = ap.parse_args()
    logs = HERE / "work/logs"
    logs.mkdir(parents=True, exist_ok=True)
    arms = a.arms.split(",")
    st = a.stages.split(",")
    jobs = []
    if "base" in st:
        jobs.append(("base", ["eval", "--arm", "base", "--tag", "base"]))
    if "sweep" in st:
        jobs += [(tag(arm, lr, 0, 0), train_args(arm, lr, 0.0, 0, a.epochs)) for arm in arms for lr in LRS[arm]]
    for name, args in jobs:
        if not (RESULTS / f"{name}.json").exists():
            run(args, logs / f"{name}.log")
    later = []
    for arm in arms:
        lr = chosen_lr(arm)
        print(f"{arm}: chosen lr {lr:g}", flush=True)
        if "seeds" in st and arm in SEED_ARMS:
            later += [(arm, lr, 0.0, s) for s in (1, 2)]
        if "kl" in st and arm in SEED_ARMS:
            later += [(arm, lr, kl, 0) for kl in ((1.0, 4.0) if arm == "bfly" else (1.0,))]
    for arm, lr, kl, seed in later:
        t = tag(arm, lr, kl, seed)
        if not (RESULTS / f"{t}.json").exists():
            run(train_args(arm, lr, kl, seed, a.epochs), logs / f"{t}.log")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
