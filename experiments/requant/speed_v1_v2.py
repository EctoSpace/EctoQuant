#!/usr/bin/env python3
"""Paired decode-speed check: v1 against v2 .ecqf on the native runner.

Same prompts as benchmarks/fair_baselines.py, no cartridge on either file, rotating order, an idle cool-down before
every run (the M4 Pro throttles after about 20 min of back-to-back GPU work). Reports per-file median decode tok/s and
the median paired ratio v2/v1 over all (prompt, repeat) rounds. Writes experiments/requant/results/speed_v1_v2.json.
"""
import argparse
import json
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "benchmarks"))
import fair_baselines as fb  # noqa: E402
import run_benchmark as rb  # noqa: E402

FILES = {"v1": Path("models/qwen3.8-27b.ecqf"), "v2": Path("models/qwen3.8-27b-v2.ecqf")}
WORK = ROOT / "experiments/requant/work/speed"
OUT = ROOT / "experiments/requant/results/speed_v1_v2.json"


def run(model: Path, prompt: str, n: int, tag: str) -> dict:
    j = WORK / f"{tag}.json"
    cmd = ["native/build/ectoquant", "run", "--model", str(model), "--tokenizer-dir", str(rb.TOKDIR), "--prompt", prompt,
           "--max-tokens", str(n), "--json", str(j.relative_to(ROOT))]
    rc, mem, so, se = rb.time_l(cmd, WORK / f"{tag}.log")
    if rc != 0:
        raise RuntimeError(se[-2000:])
    d = json.loads(j.read_text())
    return {"decode_tok_per_s": d["decode_tok_per_s"], "first_token_seconds": d["first_token_seconds"],
            "new_tokens": d["new_tokens"], "output_ids": d["output_ids"]}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--max-tokens", type=int, default=256)
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--cooldown", type=float, default=60.0)
    a = ap.parse_args()
    WORK.mkdir(parents=True, exist_ok=True)
    names, runs, step = list(FILES), {k: [] for k in FILES}, 0
    for k in names:
        run(FILES[k], fb.PROMPTS[0], 8, f"{k}_warmup")
    for pi, prompt in enumerate(fb.PROMPTS):
        for i in range(a.repeats):
            order = names[step % 2:] + names[:step % 2]
            step += 1
            for k in order:
                time.sleep(a.cooldown)
                r = run(FILES[k], prompt, a.max_tokens, f"{k}_p{pi}_r{i}")
                r.update({"prompt_index": pi, "repeat": i})
                runs[k].append(r)
                print(f"prompt {pi} repeat {i} {k}: decode {r['decode_tok_per_s']:.2f} tok/s, ttft {r['first_token_seconds']:.3f} s",
                      flush=True)
    v1 = {(r["prompt_index"], r["repeat"]): r for r in runs["v1"]}
    ratios = sorted(r["decode_tok_per_s"] / v1[(r["prompt_index"], r["repeat"])]["decode_tok_per_s"] for r in runs["v2"])
    same_out = sum(r["output_ids"] == v1[(r["prompt_index"], r["repeat"])]["output_ids"] for r in runs["v2"])
    res = {"max_tokens": a.max_tokens, "repeats": a.repeats, "cooldown_s": a.cooldown, "prompts": fb.PROMPTS,
           "files_gib": {k: (ROOT / p).stat().st_size / 2**30 for k, p in FILES.items()},
           "median_decode_tok_per_s": {k: statistics.median(r["decode_tok_per_s"] for r in rs) for k, rs in runs.items()},
           "median_ttft_s": {k: statistics.median(r["first_token_seconds"] for r in rs) for k, rs in runs.items()},
           "paired_ratio_v2_over_v1": {"median": statistics.median(ratios), "min": ratios[0], "max": ratios[-1], "rounds": len(ratios)},
           "rounds_with_identical_output": same_out,
           "runs": {k: [{x: v for x, v in r.items() if x != "output_ids"} for r in rs] for k, rs in runs.items()}}
    OUT.write_text(rb.sanitize(json.dumps(res, indent=1)), encoding="utf-8")
    print(json.dumps({x: res[x] for x in ("median_decode_tok_per_s", "median_ttft_s", "paired_ratio_v2_over_v1",
                                          "rounds_with_identical_output")}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
