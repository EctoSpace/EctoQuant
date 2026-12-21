#!/usr/bin/env python3
"""Collect the Part 2 measurements (native eval, PPL, interleaved speed, verify) into results_part2.json.

  python3 -B experiments/sct_probe/summarize.py
"""

from __future__ import annotations

import json
import statistics

import common as C

SK = C.WORK / "skill"


def load(name: str) -> dict:
    return json.loads((SK / name).read_text(encoding="utf-8"))


def speed(prefix: str) -> dict:
    out = {}
    for fast in (False, True):
        runs = [r for k in "abc" for r in load(f"speed_{prefix}_{k}.json")["runs"] if r["fast_prefill"] == fast]
        out["fast" if fast else "exact"] = {"decode_tok_per_s": [r["decode_tok_per_s"] for r in runs],
                                            "median": statistics.median(r["decode_tok_per_s"] for r in runs),
                                            "new_tokens": sorted({r["new_tokens"] for r in runs}),
                                            "first_token_median_s": statistics.median(r["first_token_seconds"] for r in runs)}
    return out


def main() -> int:
    v1 = json.loads((C.HERE / "results_verify.json").read_text())
    v2 = json.loads((C.HERE / "results_verify_kl.json").read_text())
    t1 = json.loads((C.HERE / "results_train.json").read_text())
    t2 = json.loads((C.HERE / "results_train_kl.json").read_text())
    rows = {
        "off": {"cartridge": "identity.ecpl (all-zero angles, same as no cartridge)", "kib": None, "skill_test": load("eval_off.json")["pass"]["test"],
                "ppl": load("ppl_off.json")["ppl"], "ppl_fast": load("ppl_off_fast.json")["ppl"], "speed": speed("off")},
        "on_run1": {"cartridge": v1["ecpl"], "kib": v1["file_kib"], "frob_drift": v1["frob_rel_drift_max"], "row_drift": v1["row_rel_drift_max"],
                    "weight_change": v1["weight_rel_change_mean"], "skill_test": load("eval_on.json")["pass"]["test"],
                    "skill_test_fast": load("eval_on_fast.json")["pass"]["test"], "ppl": load("ppl_on.json")["ppl"],
                    "ppl_fast": load("ppl_on_fast.json")["ppl"], "speed": speed("on"), "train_seconds": t1["train_seconds"],
                    "ce": [t1["ce_base"], t1["ce_trained_int8"]]},
        "on_run2_kl": {"cartridge": v2["ecpl"], "kib": v2["file_kib"], "frob_drift": v2["frob_rel_drift_max"], "row_drift": v2["row_rel_drift_max"],
                       "weight_change": v2["weight_rel_change_mean"], "skill_test": load("eval_on_kl.json")["pass"]["test"],
                       "ppl": load("ppl_on_kl.json")["ppl"], "ppl_fast": load("ppl_on_kl_fast.json")["ppl"],
                       "train_seconds": t2["train_seconds"], "ce": [t2["ce_base"], t2["ce_trained_int8"]],
                       "anchor_kl": [t2["anchor_kl_base"], t2["anchor_kl_int8"]]},
    }
    off_txt = {r["i"]: r["text"] for r in load("eval_off.json")["rows"]}
    on_txt = {r["i"]: r["text"] for r in load("eval_on.json")["rows"]}
    samples = [{"prompt": r["prompt"], "off": off_txt[r["i"]], "on": on_txt[r["i"]]} for r in load("eval_on.json")["rows"] if r["i"] in (0, 5)]
    rec = {"rows": rows, "ecqf_unchanged": v1["ecqf_unchanged"] and v2["ecqf_unchanged"], "ecqf_sha256": v1["ecqf_sha256_after"],
           "inspect": [v1["inspect"], v2["inspect"]], "samples": samples}
    C.save_json(C.HERE / "results_part2.json", rec)
    print(json.dumps(rows, indent=1)[:3500])
    for s in samples:
        print("\nPROMPT", s["prompt"], "\nOFF", repr(s["off"][:400]), "\nON ", repr(s["on"]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
