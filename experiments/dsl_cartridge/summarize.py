#!/usr/bin/env python3
"""Collect every Step 3 result into results/summary.json and print markdown tables.

Per run: size, skill (teacher-forced greedy exact match on dev / test / ood) and forgetting (perplexity ratio against
the base model on the same WikiText-2 and Python windows, with a 95% paired bootstrap interval over windows).
Per arm and anchor weight: mean and range over seeds. Native decoding results are listed as they are.

  python3 -B experiments/dsl_cartridge/summarize.py
"""

from __future__ import annotations

import json
import math
import random
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"
ORDER = {"bfly": 0, "lora1": 1, "lora4": 2}


def ratio_ci(base: list[dict], other: list[dict], reps: int = 4000, seed: int = 1234) -> tuple[float, float, float]:
    assert [b["key"] for b in base] == [o["key"] for o in other]
    rng = random.Random(seed)
    d = [(o["nll"] - b["nll"], b["n"]) for b, o in zip(base, other)]
    point = math.exp(math.fsum(x for x, _ in d) / sum(n for _, n in d))
    stats = []
    for _ in range(reps):
        pick = [d[rng.randrange(len(d))] for _ in d]
        stats.append(math.exp(math.fsum(x for x, _ in pick) / sum(n for _, n in pick)))
    stats.sort()
    return point, stats[int(0.025 * reps)], stats[int(0.975 * reps) - 1]


def pct(x: float) -> str:
    return f"{(x - 1) * 100:+.2f}%"


def main() -> int:
    base = json.loads((RESULTS / "base.json").read_text())
    runs = []
    for f in sorted(RESULTS.glob("*_s[0-9].json")):
        r = json.loads(f.read_text())
        if "wiki_subset" not in r:
            continue
        m = r["meta"]
        row = {"tag": r["tag"], "arm": m["arm"], "lr": m["lr"], "kl": m["kl"], "seed": m["seed"], "params": m["params"],
               "int8_bytes": m["int8_bytes"], "ecpl_bytes": m.get("ecpl_bytes"), "train_seconds": r["train_seconds"]}
        for s in ("dev", "test", "ood"):
            row[f"{s}_exact"] = r["skill"][s]["exact"]
            row[f"{s}_n"] = r["skill"][s]["n"]
            row[f"{s}_tok_acc"] = r["skill"][s]["tok_acc"]
        for k in ("wiki_subset", "code"):
            row[f"{k}_ppl"] = r[k]["ppl"]
            row[f"{k}_ratio"], row[f"{k}_lo"], row[f"{k}_hi"] = ratio_ci(base[k]["windows"], r[k]["windows"])
        full = RESULTS / f"{r['tag']}__wiki_full.json"
        if full.exists() and (RESULTS / "base__wiki_full.json").exists():
            bf = json.loads((RESULTS / "base__wiki_full.json").read_text())
            row["wiki_full_ppl"] = json.loads(full.read_text())["ppl"]
            row["wiki_full_ratio"], row["wiki_full_lo"], row["wiki_full_hi"] = ratio_ci(bf["windows"], json.loads(full.read_text())["windows"])
        runs.append(row)
    runs.sort(key=lambda x: (ORDER.get(x["arm"], 9), x["kl"], x["lr"], x["seed"]))
    out = {"base": {s: {"exact": base["skill"][s]["exact"], "n": base["skill"][s]["n"], "tok_acc": base["skill"][s]["tok_acc"]}
                    for s in ("dev", "test", "ood")} | {"wiki_subset_ppl": base["wiki_subset"]["ppl"], "code_ppl": base["code"]["ppl"]},
           "runs": runs, "native": {}}
    print(f"base: test exact {base['skill']['test']['exact']}/{base['skill']['test']['n']}, ood {base['skill']['ood']['exact']}/"
          f"{base['skill']['ood']['n']}, wiki subset PPL {base['wiki_subset']['ppl']:.4f}, code PPL {base['code']['ppl']:.4f}\n")
    print("| run | params | dev | test | ood | test tok acc | WikiText PPL change [95% CI] | Python PPL change [95% CI] |")
    print("|---|---|---|---|---|---|---|---|")
    for r in runs:
        print(f"| {r['tag']} | {r['params']:,} | {r['dev_exact']}/{r['dev_n']} | {r['test_exact']}/{r['test_n']} | {r['ood_exact']}/{r['ood_n']} | "
              f"{r['test_tok_acc']:.4f} | {pct(r['wiki_subset_ratio'])} [{pct(r['wiki_subset_lo'])}, {pct(r['wiki_subset_hi'])}] | "
              f"{pct(r['code_ratio'])} [{pct(r['code_lo'])}, {pct(r['code_hi'])}] |")
    groups: dict = {}
    for r in runs:
        groups.setdefault((r["arm"], r["lr"], r["kl"]), []).append(r)
    agg = []
    print("\n| arm | lr | anchor KL | seeds | test exact mean (range) | ood exact mean (range) | WikiText PPL change mean (range) | Python PPL change mean (range) |")
    print("|---|---|---|---|---|---|---|---|")
    for (arm, lr, kl), rs in sorted(groups.items(), key=lambda kv: (ORDER.get(kv[0][0], 9), kv[0][2], kv[0][1])):
        g = {"arm": arm, "lr": lr, "kl": kl, "seeds": len(rs)}
        for k in ("test_exact", "ood_exact", "wiki_subset_ratio", "code_ratio"):
            v = [r[k] for r in rs]
            g[k] = {"mean": sum(v) / len(v), "min": min(v), "max": max(v)}
        agg.append(g)
        f = lambda k: f"{g[k]['mean']:.1f} ({g[k]['min']}-{g[k]['max']})"
        p = lambda k: f"{pct(g[k]['mean'])} ({pct(g[k]['min'])} to {pct(g[k]['max'])})"
        print(f"| {arm} | {lr:g} | {kl:g} | {len(rs)} | {f('test_exact')} | {f('ood_exact')} | {p('wiki_subset_ratio')} | {p('code_ratio')} |")
    out["groups"] = agg
    for f in sorted(RESULTS.glob("native_*.json")):
        r = json.loads(f.read_text())
        out["native"][r["tag"]] = {s: {k: v[k] for k in ("n", "exact", "exec", "mean_prompt_tokens")} for s, v in r["splits"].items()}
        print(f"\nnative {r['tag']} ({r['mode']}): " + ", ".join(f"{s} exact {v['exact']}/{v['n']}, exec {v['exec']}/{v['n']}, "
                                                          f"prompt {v['mean_prompt_tokens']:.0f} tok" for s, v in r["splits"].items()))
    (RESULTS / "summary.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.dont_write_bytecode = True
    raise SystemExit(main())
