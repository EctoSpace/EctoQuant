"""Run MBPP asserts against generated code (or the reference code) and report pass@1.

Each program runs in a fresh `python -I` subprocess, inside its own empty temporary
folder, with a minimal environment, no stdin and a timeout. On Windows this is process
isolation only (no filesystem or network jail); the report must say so.

Usage (one line):
  python exec_code.py --data <mbpp.jsonl> --split test --completions <arm.jsonl> --out <results.json>
  python exec_code.py --data <mbpp.jsonl> --split test --reference --out <reference.json>
"""
import argparse
import json
import os
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from mbpp_common import clean_code, extract_code, load, program  # noqa: E402


def run_one(src, timeout, python):
    env = {k: os.environ[k] for k in ("SYSTEMROOT", "PATH", "TEMP", "TMP") if k in os.environ}
    env["PYTHONHASHSEED"] = "0"
    with tempfile.TemporaryDirectory(prefix="mbpp_run_") as d:
        f = Path(d) / "prog.py"
        f.write_text(src, encoding="utf-8")
        try:
            r = subprocess.run([python, "-I", str(f)], cwd=d, env=env, stdin=subprocess.DEVNULL,
                               capture_output=True, timeout=timeout)
            if r.returncode == 0:
                return "pass", ""
            err = r.stderr.decode("utf-8", "replace").strip().splitlines()
            return "fail", (err[-1] if err else f"exit {r.returncode}")[:300]
        except subprocess.TimeoutExpired:
            return "timeout", ""


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True)
    ap.add_argument("--split", default="test", choices=["test", "dev"])
    ap.add_argument("--completions", default="")
    ap.add_argument("--reference", action="store_true", help="run the dataset's own code (harness ceiling)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--timeout", type=float, default=10.0)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--python", default=sys.executable, help="interpreter for the programs; same for every arm")
    a = ap.parse_args()

    rows = load(a.data, a.split)
    if a.reference:
        codes = {r["task_id"]: clean_code(r["code"]) for r in rows}
        label = "reference"
    else:
        comp = {}
        for line in Path(a.completions).read_text(encoding="utf-8").splitlines():
            if line.strip():
                j = json.loads(line)
                comp[j["task_id"]] = j["completion"]
        missing = [r["task_id"] for r in rows if r["task_id"] not in comp]
        if missing:
            raise SystemExit(f"completions missing for {len(missing)} tasks, first {missing[:5]}")
        codes = {r["task_id"]: extract_code(comp[r["task_id"]]) for r in rows}
        label = Path(a.completions).name

    t0 = time.time()
    with ThreadPoolExecutor(a.workers) as ex:
        res = list(ex.map(lambda r: run_one(program(r, codes[r["task_id"]]), a.timeout, a.python), rows))
    per = [{"task_id": r["task_id"], "status": s, "error": e} for r, (s, e) in zip(rows, res)]
    n_pass = sum(p["status"] == "pass" for p in per)
    summary = {
        "source": label, "split": a.split, "n": len(rows), "passed": n_pass,
        "pass_at_1": round(n_pass / len(rows), 4),
        "timeouts": sum(p["status"] == "timeout" for p in per),
        "python": a.python, "timeout_s": a.timeout, "seconds": round(time.time() - t0, 1),
        "sandbox": "fresh python -I subprocess, empty temp folder, minimal env, no stdin, timeout; no fs or network jail",
        "per_task": per,
    }
    Path(a.out).write_text(json.dumps(summary, indent=1), encoding="utf-8")
    print(f"[DONE] {label} {a.split}: {n_pass}/{len(rows)} pass@1 {summary['pass_at_1']:.4f}, "
          f"{summary['timeouts']} timeouts, {summary['seconds']} s")


if __name__ == "__main__":
    main()
