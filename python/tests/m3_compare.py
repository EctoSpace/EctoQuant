#!/usr/bin/env python3
"""Milestone 3: native Metal runner vs MLX reference runner, top-10 logits at every prompt position,
with the shipped identity plate and with a nonzero (random, 3 percent of angles) Butterfly cartridge.

  python3 -B python/tests/m3_compare.py [--model models/qwen3.8-27b-v2.ecqf]

Runs the two runners one after the other (never concurrently), on identical token ids.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "python"))
import ecqformat as ef  # noqa: E402

TOKDIR = ROOT / "sidecars/qwen3.8-27b"
FAST_MAX_LOGIT_DIFF = 0.5   # --fast-prefill: max |logit diff| over the top-10 at any position
FAST_MIN_TOP1 = 0.98        # --fast-prefill: minimum fraction of positions with the same top-1 token
PROMPT = ("Write a Python function `merge_intervals(intervals)` that merges overlapping closed intervals and returns "
          "them sorted. Include a docstring and a short usage example.")


def random_cartridge(model: Path, out: Path, keep: float = 0.03, amp: float = 0.05, seed: int = 11) -> int:
    bm = ef.open_base(model)
    rng = np.random.default_rng(seed)
    plates = []
    for name, d in ef.plated_modules(bm.manifest):
        S, half = len(d["phase_strides"]), d["in"] // 2
        q = np.zeros(S * half, dtype=np.int8)
        idx = rng.choice(S * half, size=max(1, int(keep * S * half)), replace=False)
        q[idx] = rng.integers(-127, 128, size=idx.size).astype(np.int8)
        plates.append(ef.Plate(name, list(d["phase_strides"]), half, amp / 127.0, q.tobytes()))
    blob = ef.build_ecpl(plates, bm.fingerprint, {"name": "random-test", "keep": keep, "max_abs_theta": amp, "seed": seed})
    out.write_bytes(blob)
    return len(blob)


def compare(a: dict, b: dict) -> dict:
    ta, tb = a["top10"], b["top10"]
    assert len(ta) == len(tb)
    maxd, top1, sets = 0.0, 0, 0
    for x, y in zip(ta, tb):
        dx, dy = dict((int(i), v) for i, v in x), dict((int(i), v) for i, v in y)
        common = set(dx) & set(dy)
        maxd = max(maxd, max(abs(dx[i] - dy[i]) for i in common))
        top1 += int(x[0][0] == y[0][0])
        sets += int(set(dx) == set(dy))
    return {"positions": len(ta), "max_abs_logit_diff_top10": maxd, "top1_agree": top1, "top10_set_agree": sets}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", type=Path, default=ROOT / "models/qwen3.8-27b-v2.ecqf")
    ap.add_argument("--work", type=Path, default=ROOT / "reports/m3_work")
    a = ap.parse_args()
    a.work.mkdir(parents=True, exist_ok=True)
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(str(TOKDIR), local_files_only=True)
    chat = tok.apply_chat_template([{"role": "user", "content": PROMPT}], tokenize=False, add_generation_prompt=True,
                                   enable_thinking=False)
    ids = tok(chat, add_special_tokens=False)["input_ids"]
    ids_file = a.work / "ids.txt"
    ids_file.write_text(" ".join(map(str, ids)))
    short_file = a.work / "ids_short.txt"
    short_file.write_text(" ".join(map(str, ids[:24])))
    cart = a.work / "random_3pct.ecpl"
    nbytes = random_cartridge(a.model, cart)
    chk = subprocess.run([sys.executable, "-B", str(ROOT / "python/inspect_ecqf.py"), str(cart), "--base", str(a.model)],
                         capture_output=True, text=True)
    print(chk.stdout.strip().splitlines()[-1], f"(random cartridge {nbytes:,} bytes)")

    long_text = (ROOT / "spec/FORMAT_SPEC.md").read_text(encoding="utf-8")[:2600] + "\n\nSummarize the format above in three bullet points."
    long_chat = tok.apply_chat_template([{"role": "user", "content": long_text}], tokenize=False, add_generation_prompt=True,
                                        enable_thinking=False)
    long_ids = tok(long_chat, add_special_tokens=False)["input_ids"]
    long_file = a.work / "ids_long.txt"
    long_file.write_text(" ".join(map(str, long_ids)))

    report = {"prompt_tokens": len(ids), "long_prompt_tokens": len(long_ids), "cartridge_bytes": nbytes, "runs": {}}
    ok = chk.returncode == 0 and len(long_ids) > 256
    # The long case crosses the native 128-token prefill chunk boundary at least twice (cached attention + carried state).
    # The *_fast cases run the opt-in --fast-prefill path (half-precision GEMM) against the same reference; they are
    # gated loosely (FAST_* below) because that path is not meant to be bit-identical.
    plan = (("identity", ROOT / "models/identity.ecpl", ids_file, False), ("random_3pct", cart, ids_file, False),
            ("identity_long", ROOT / "models/identity.ecpl", long_file, False),
            ("random_short", cart, short_file, False),
            ("random_short_fast", cart, short_file, True),  # 24 tokens: the fast GEMM's 32-token tile, plate active
            ("identity_fast", ROOT / "models/identity.ecpl", ids_file, True),
            ("identity_long_fast", ROOT / "models/identity.ecpl", long_file, True))
    for label, ecpl, idf, fast in plan:
        ref_label = label.removesuffix("_fast")
        nj, rj = a.work / f"native_{label}.json", a.work / f"ref_{ref_label}.json"
        r1 = subprocess.run([str(ROOT / "native/build/ectoquant"), "score", "--model", str(a.model), "--tokenizer-dir", str(TOKDIR),
                             "--ids-file", str(idf), "--json", str(nj), "--ecpl", str(ecpl)] + (["--fast-prefill"] if fast else []),
                            capture_output=True, text=True)
        if r1.returncode != 0:
            print(r1.stderr)
            return 1
        if not fast:
            r2 = subprocess.run([sys.executable, "-B", str(ROOT / "python/reference_runner.py"), "--model", str(a.model),
                                 "--ids-file", str(idf), "--score-json", str(rj), "--ecpl", str(ecpl)], capture_output=True, text=True)
            if r2.returncode != 0:
                print(r2.stderr[-2000:])
                return 1
        c = compare(json.loads(nj.read_text()), json.loads(rj.read_text()))
        report["runs"][label] = c
        if fast:
            good = c["max_abs_logit_diff_top10"] < FAST_MAX_LOGIT_DIFF and c["top1_agree"] >= FAST_MIN_TOP1 * c["positions"]
        else:
            good = c["max_abs_logit_diff_top10"] < 1e-2 and c["top1_agree"] == c["positions"]
        ok &= good
        print(f"{label:18s} positions {c['positions']}  top-1 agree {c['top1_agree']}/{c['positions']}  "
              f"top-10 set agree {c['top10_set_agree']}/{c['positions']}  max |logit diff| {c['max_abs_logit_diff_top10']:.2e}"
              f"  {'PASS' if good else 'FAIL'}")
    ni = json.loads((a.work / "native_identity.json").read_text())
    nr = json.loads((a.work / "native_random_3pct.json").read_text())
    shift = compare(ni, nr)
    report["plate_effect_native"] = shift
    print(f"plate effect (native identity vs native random cartridge): max top-10 logit change {shift['max_abs_logit_diff_top10']:.3f}, "
          f"top-1 changed at {shift['positions'] - shift['top1_agree']} of {shift['positions']} positions")
    ok &= shift["max_abs_logit_diff_top10"] > 1e-3
    (ROOT / "reports/m3_compare.json").write_text(json.dumps(report, indent=1))
    print(f"\nM3 parity {'PASS' if ok else 'FAIL'}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
