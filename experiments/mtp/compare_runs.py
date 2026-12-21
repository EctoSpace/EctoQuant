#!/usr/bin/env python3
"""Compare two native run logs (ectoquant run --json): token identity, bitwise top-10 logits, speed, MTP statistics.

  python3 -B experiments/mtp/compare_runs.py PLAIN.json SPEC.json
"""
from __future__ import annotations

import json
import sys


def main() -> int:
    a, b = (json.load(open(p)) for p in sys.argv[1:3])
    ids_same = a["output_ids"] == b["output_ids"]
    first_diff = next((i for i, (x, y) in enumerate(zip(a["output_ids"], b["output_ids"])) if x != y), None)
    steps_same = sum(1 for x, y in zip(a["steps"], b["steps"]) if x["top10"] == y["top10"])
    res = {"tokens": [len(a["output_ids"]), len(b["output_ids"])], "ids_identical": ids_same, "first_diff": first_diff,
           "top10_identical_steps": f"{steps_same}/{min(len(a['steps']), len(b['steps']))}",
           "decode_tok_per_s": [a["decode_tok_per_s"], b["decode_tok_per_s"]],
           "speedup": b["decode_tok_per_s"] / a["decode_tok_per_s"] if a["decode_tok_per_s"] else None,
           "first_token_seconds": [a["first_token_seconds"], b["first_token_seconds"]],
           "spec_drafts": b.get("spec_drafts"), "spec_accepted": b.get("spec_accepted"),
           "spec_acceptance": b.get("spec_acceptance"), "mtp_seconds": b.get("mtp_seconds"), "decode_seconds": b.get("decode_seconds")}
    print(json.dumps(res, indent=1))
    return 0 if ids_same else 1


if __name__ == "__main__":
    raise SystemExit(main())
