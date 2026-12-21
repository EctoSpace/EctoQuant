#!/usr/bin/env python3
"""Compare the hosts that drive libectoquant: the C CLI and a Python ctypes host.

Both make the same C calls (ecq_open, ecq_generate with the chat template, ecq_close), so decode speed should be
the same; what can differ is process start-up, wall time and memory of the host itself, and whether the tokens are
identical. Interleaved, rotating order, idle cool-down before every run. Writes experiments/hosts/results/host_bench.json.
"""
import argparse
import json
import re
import statistics
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
WORK = ROOT / "experiments/hosts/work"
OUT = ROOT / "experiments/hosts/results/host_bench.json"
MODEL, TOK = "models/qwen3.8-27b-v2.ecqf", "sidecars/qwen3.8-27b"
PROMPT = "Write a Python function is_prime(n)."


def cmd(host: str, n: int, j: str) -> list[str]:
    if host == "c_cli":
        return ["native/build/ectoquant", "run", "--model", MODEL, "--tokenizer-dir", TOK, "--prompt", PROMPT, "--max-tokens", str(n), "--json", j]
    return [sys.executable, "-B", "experiments/hosts/py_host.py", MODEL, TOK, PROMPT, str(n), j]


def run(host: str, n: int, tag: str) -> dict:
    j = f"experiments/hosts/work/{tag}.json"
    t0 = time.perf_counter()
    r = subprocess.run(["/usr/bin/time", "-l", *cmd(host, n, j)], capture_output=True, text=True, cwd=ROOT)
    wall = time.perf_counter() - t0
    if r.returncode != 0:
        raise RuntimeError(f"{host}: exit {r.returncode}\n{r.stderr[-1500:]}")
    d = json.loads((ROOT / j).read_text())
    rss = re.search(r"(\d+)\s+maximum resident set size", r.stderr)
    return {"wall_s": wall, "first_token_s": d["first_token_seconds"], "decode_tok_per_s": d["decode_tok_per_s"],
            "new_tokens": d["new_tokens"], "max_rss_gib": int(rss.group(1)) / 2**30 if rss else None, "output_ids": d["output_ids"]}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--max-tokens", type=int, default=128)
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--cooldown", type=float, default=30.0)
    a = ap.parse_args()
    WORK.mkdir(parents=True, exist_ok=True)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    hosts = ["c_cli", "python"]
    for h in hosts:
        run(h, 4, f"{h}_warmup")
    runs = {h: [] for h in hosts}
    for i in range(a.repeats):
        order = hosts[i % len(hosts):] + hosts[:i % len(hosts)]
        for h in order:
            time.sleep(a.cooldown)
            r = run(h, a.max_tokens, f"{h}_r{i}")
            runs[h].append(r)
            print(f"repeat {i} {h:6s}: wall {r['wall_s']:.2f} s, first token {r['first_token_s']:.3f} s, "
                  f"decode {r['decode_tok_per_s']:.2f} tok/s, max RSS {r['max_rss_gib']:.2f} GiB", flush=True)
    ref = runs["c_cli"][0]["output_ids"]
    res = {"model": MODEL, "prompt": PROMPT, "max_tokens": a.max_tokens, "repeats": a.repeats, "cooldown_s": a.cooldown,
           "all_outputs_identical": all(r["output_ids"] == ref for rs in runs.values() for r in rs),
           "median": {h: {k: statistics.median(r[k] for r in rs) for k in ("wall_s", "first_token_s", "decode_tok_per_s", "max_rss_gib")}
                      for h, rs in runs.items()},
           "runs": {h: [{k: v for k, v in r.items() if k != "output_ids"} for r in rs] for h, rs in runs.items()}}
    OUT.write_text(json.dumps(res, indent=1), encoding="utf-8")
    print(json.dumps({k: res[k] for k in ("all_outputs_identical", "median")}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
