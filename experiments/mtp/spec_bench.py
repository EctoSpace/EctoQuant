#!/usr/bin/env python3
"""Speculative decoding with the model's own MTP head: measured speed, draft acceptance and token identity.

Every prompt is decoded greedily twice per repeat by the native CLI, once plain and once with `--mtp` (one drafted
token per step, checked by the main model). Order alternates between repeats (plain first, then MTP first) to cancel
thermal drift, with a cooldown before every run. A fresh process per run. Checks per prompt:
  - token identity: every run (plain and MTP, all repeats) produces the same output ids;
  - bitwise logits: the top-10 (token, logit) list of every step is identical between plain and MTP runs.

Suites:
  general    v2 model + v2 head, 11 everyday prompts (code, prose, lists, translation), chat template
  cartridge  v1 model + v1 head + a trained Butterfly cartridge (.ecpl) active in both arms; Toyl translation
             prompts from the Step 3 test and OOD splits plus 3 everyday prompts

  python3 -B experiments/mtp/spec_bench.py --suite general [--max-tokens 256] [--repeats 2] [--cooldown 20]
  python3 -B experiments/mtp/spec_bench.py --suite cartridge --ecpl experiments/dsl_cartridge/work/adapters/bfly_lr0.001_kl0_s0.ecpl
"""
from __future__ import annotations

import argparse
import json
import statistics as st
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
CLI = ROOT / "native/build/ectoquant"
TOKDIR = ROOT / "sidecars/qwen3.8-27b"
WORK = HERE / "work/spec_bench"
RESULTS = HERE / "results"

GENERAL = [
    "Explain in three short paragraphs why the sky is blue.",
    "Write a Python function that returns the n-th Fibonacci number iteratively, with a docstring.",
    "List five practical tips for keeping a sourdough starter healthy.",
    "Summarize the causes of the French Revolution in about 100 words.",
    "Write a short bash script that counts the lines of every .py file in a directory tree and prints the total.",
    "What is the difference between a process and a thread? Answer for a beginner.",
    "Translate into German: 'The meeting has been moved to Thursday at three o'clock.'",
    "Write a haiku about a lighthouse in winter, then explain its imagery in two sentences.",
    "Write a Python function `merge_intervals(intervals)` that merges overlapping closed intervals and returns them sorted. "
    "Include a docstring and a short usage example.",
    "Explain in plain language why the sky is blue and sunsets are red, in about 150 words.",
    "Write a short step-by-step guide to creating a Python virtual environment and installing a package into it.",
]


def rel(p: Path) -> str:
    p = Path(p).resolve()
    return str(p.relative_to(ROOT)) if p.is_relative_to(ROOT) else p.name


def run(model: Path, head: Path | None, ecpl: Path | None, prompt: dict, max_tokens: int, out: Path) -> dict:
    cmd = [str(CLI), "run", "--model", str(model), "--tokenizer-dir", str(TOKDIR), "--max-tokens", str(max_tokens), "--json", str(out)]
    if ecpl:
        cmd += ["--ecpl", str(ecpl)]
    if head:
        cmd += ["--mtp", str(head)]
    if "ids" in prompt:
        f = out.with_suffix(".ids")
        f.write_text(" ".join(map(str, prompt["ids"])))
        cmd += ["--ids-file", str(f)]
    else:
        cmd += ["--prompt", prompt["text"]]
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(f"{' '.join(cmd[:3])} failed: {r.stderr[-800:]}")
    return json.loads(out.read_text())


def prompts_for(suite: str, n_toyl: int) -> list[dict]:
    if suite == "general":
        return [{"name": f"general_{i}", "text": t} for i, t in enumerate(GENERAL)]
    data = json.loads((ROOT / "experiments/dsl_cartridge/work/data.json").read_text())
    ids = json.loads((ROOT / "experiments/dsl_cartridge/work/ids.json").read_text())["examples"]
    out = []
    for split in ("test", "ood"):
        for r in data[split][:n_toyl]:
            v = ids[r["id"]]
            out.append({"name": f"toyl_{r['id']}", "ids": v["ids"][:v["P"]]})
    out += [{"name": f"general_{i}", "text": GENERAL[i]} for i in (0, 1, 6)]
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--suite", choices=("general", "cartridge"), required=True)
    ap.add_argument("--model", type=Path)
    ap.add_argument("--mtp", type=Path)
    ap.add_argument("--ecpl", type=Path)
    ap.add_argument("--max-tokens", type=int, default=256)
    ap.add_argument("--repeats", type=int, default=2)
    ap.add_argument("--cooldown", type=float, default=20.0)
    ap.add_argument("--toyl", type=int, default=5, help="Toyl prompts per split (cartridge suite)")
    a = ap.parse_args()
    v1 = a.suite == "cartridge"
    model = a.model or ROOT / ("models/qwen3.8-27b.ecqf" if v1 else "models/qwen3.8-27b-v2.ecqf")
    head = a.mtp or ROOT / ("models/qwen3.8-27b.mtp.ecqf" if v1 else "models/qwen3.8-27b-v2.mtp.ecqf")
    if v1 and not a.ecpl:
        raise SystemExit("--suite cartridge needs --ecpl")
    WORK.mkdir(parents=True, exist_ok=True)
    prompts = prompts_for(a.suite, a.toyl)
    git = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, cwd=ROOT).stdout.strip()
    res = {"suite": a.suite, "model": rel(model), "mtp_head": rel(head), "ecpl": rel(a.ecpl) if a.ecpl else None,
           "max_tokens": a.max_tokens, "repeats": a.repeats, "cooldown_s": a.cooldown, "git": git,
           "machine": "Apple M4 Pro (20-core GPU, 48 GB)", "prompts": []}
    out_f = RESULTS / f"spec_bench_{a.suite}.json"
    t_all = time.time()
    for pi, p in enumerate(prompts):
        runs = {"plain": [], "mtp": []}
        logs = {"plain": [], "mtp": []}
        for rep in range(a.repeats):
            order = ("plain", "mtp") if rep % 2 == 0 else ("mtp", "plain")
            for arm in order:
                time.sleep(a.cooldown)
                g = run(model, head if arm == "mtp" else None, a.ecpl, p, a.max_tokens, WORK / f"{p['name']}_{arm}_{rep}.json")
                logs[arm].append(g)
                runs[arm].append({"decode_tok_per_s": g["decode_tok_per_s"], "first_token_seconds": g["first_token_seconds"],
                                  "new_tokens": g["new_tokens"], "spec_drafts": g.get("spec_drafts", 0),
                                  "spec_accepted": g.get("spec_accepted", 0), "mtp_seconds": g.get("mtp_seconds", 0.0)})
        ref = logs["plain"][0]
        ids_ok = all(g["output_ids"] == ref["output_ids"] for arm in logs for g in logs[arm])
        top_ok = all([s["top10"] for s in g["steps"]] == [s["top10"] for s in ref["steps"]] for arm in logs for g in logs[arm])
        pairs = [m["decode_tok_per_s"] / q["decode_tok_per_s"] for m, q in zip(runs["mtp"], runs["plain"])]
        drafts = sum(r["spec_drafts"] for r in runs["mtp"])
        acc = sum(r["spec_accepted"] for r in runs["mtp"])
        row = {"name": p["name"], "prompt_tokens": len(ref["prompt_ids"]), "new_tokens": ref["new_tokens"],
               "token_identical": ids_ok, "top10_bitwise_identical": top_ok, "acceptance": acc / drafts if drafts else None,
               "drafts": drafts, "accepted": acc, "median_plain_tok_s": st.median(r["decode_tok_per_s"] for r in runs["plain"]),
               "median_mtp_tok_s": st.median(r["decode_tok_per_s"] for r in runs["mtp"]), "paired_speedups": pairs, "runs": runs}
        res["prompts"].append(row)
        print(f"[{pi + 1}/{len(prompts)}] {p['name']:16s} identical {ids_ok} bitwise {top_ok} accept {row['acceptance']:.3f} "
              f"plain {row['median_plain_tok_s']:.2f} mtp {row['median_mtp_tok_s']:.2f} tok/s  ({time.time() - t_all:.0f} s)", flush=True)
        P = res["prompts"]
        all_pairs = [x for r in P for x in r["paired_speedups"]]
        res["summary"] = {
            "prompts": len(P), "all_token_identical": all(r["token_identical"] for r in P),
            "all_top10_bitwise_identical": all(r["top10_bitwise_identical"] for r in P),
            "acceptance_overall": sum(r["accepted"] for r in P) / max(1, sum(r["drafts"] for r in P)),
            "median_plain_tok_s": st.median(x["decode_tok_per_s"] for r in P for x in r["runs"]["plain"]),
            "median_mtp_tok_s": st.median(x["decode_tok_per_s"] for r in P for x in r["runs"]["mtp"]),
            "paired_speedup_median": st.median(all_pairs), "paired_speedup_min": min(all_pairs), "paired_speedup_max": max(all_pairs),
            "median_first_token_s": {arm: st.median(x["first_token_seconds"] for r in P for x in r["runs"][arm]) for arm in ("plain", "mtp")},
            "seconds": time.time() - t_all}
        RESULTS.mkdir(parents=True, exist_ok=True)
        out_f.write_text(json.dumps(res, indent=1))
    print(json.dumps(res["summary"], indent=1))
    return 0 if res["summary"]["all_token_identical"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
