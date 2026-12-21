#!/usr/bin/env python3
"""One-GPU-job-at-a-time queue for the overnight experiments.

Reads experiments/queue/jobs.json on every iteration (jobs can be appended while it runs), runs the first job that is
neither done nor failed, and records the outcome in work/status.json. Before each job it waits until no other heavy
process (MLX, native runner, llama.cpp, torch quantization) is running and at least --min-free percent of memory is
free, so a second session or a leftover process cannot overlap with it.

  python3 -B experiments/queue/run_queue.py [--min-free 45]
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
WORK = HERE / "work"
HEAVY = re.compile(r"(dsl_adapter|requant_gate|heal\.py|vision_ref|mtp_accept|verify_cost|native_eval|wikitext_full_ppl|"
                   r"wikitext_ppl|fair_baselines|run_benchmark|mlx_baseline|build/ectoquant|llama_ppl|llama-cli|mlx_lm)")


def heavy_running() -> list[str]:
    out = subprocess.run(["ps", "-axo", "pid=,command="], capture_output=True, text=True).stdout
    me = os.getpid()
    hits = []
    for ln in out.splitlines():
        pid, _, cmd = ln.strip().partition(" ")
        if int(pid) == me or "run_queue.py" in cmd or not cmd.lstrip().split()[0].lower().endswith(("python", "python3", "ectoquant", "llama_ppl")):
            continue
        if HEAVY.search(cmd):
            hits.append(f"{pid} {cmd[:120]}")
    return hits


def free_percent() -> int:
    out = subprocess.run(["memory_pressure"], capture_output=True, text=True).stdout
    m = re.search(r"free percentage:\s*(\d+)%", out)
    return int(m.group(1)) if m else 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--min-free", type=int, default=45)
    a = ap.parse_args()
    WORK.mkdir(parents=True, exist_ok=True)
    status_f = WORK / "status.json"
    status = json.loads(status_f.read_text()) if status_f.exists() else {}
    while True:
        jobs = json.loads((HERE / "jobs.json").read_text())
        todo = [j for j in jobs if status.get(j["name"], {}).get("state") not in ("done", "failed")]
        if not todo:
            print("queue empty", flush=True)
            return 0
        job = todo[0]
        waited = 0
        while True:
            busy, free = heavy_running(), free_percent()
            if not busy and free >= a.min_free:
                break
            if waited % 300 == 0:
                print(f"waiting before {job['name']}: free {free}%, busy {busy[:2]}", flush=True)
            time.sleep(30)
            waited += 30
        log = WORK / f"{job['name']}.log"
        t0 = time.time()
        status[job["name"]] = {"state": "running", "started": time.strftime("%H:%M:%S")}
        status_f.write_text(json.dumps(status, indent=1))
        print(f"start {job['name']}: {job['cmd']}", flush=True)
        with open(log, "w") as f:
            r = subprocess.run(job["cmd"], shell=True, cwd=ROOT, stdout=f, stderr=subprocess.STDOUT)
        state = "done" if r.returncode == 0 else "failed"
        status[job["name"]] = {"state": state, "exit": r.returncode, "seconds": round(time.time() - t0), "log": str(log.relative_to(ROOT))}
        status_f.write_text(json.dumps(status, indent=1))
        print(f"{state} {job['name']} in {time.time() - t0:.0f} s (exit {r.returncode})", flush=True)
        time.sleep(20)


if __name__ == "__main__":
    sys.dont_write_bytecode = True
    raise SystemExit(main())
