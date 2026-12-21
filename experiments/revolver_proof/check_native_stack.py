#!/usr/bin/env python3
"""Checks of cartridge stacking (Shotgun) and hot swapping (Revolver) in the native runner, with the model loaded once.

1. After any sequence of swaps, every set of cartridges gives top-10 logits bit-identical to a fresh process that
   loads only that set (the native CLI, one process per set).
2. Clearing the cartridges returns the exact base logits, so nothing else in the model changed.
3. Stacking matches the MLX reference runner, which composes the rotations independently (python/reference_runner.py
   with --ecpl repeated), and the order matters (a + b is not b + a).
4. Norm: the stacked rotation of random vectors keeps their length to float32 rounding.

Uses the seeded random cartridges from make_test_cartridges.py (no training).

uv run python -B experiments/revolver_proof/check_native_stack.py
"""

from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.dont_write_bytecode = True
sys.path.insert(0, str(ROOT / "python"))
sys.path.insert(0, str(ROOT / "python" / "tests"))
from ecq_native import Native  # noqa: E402
from m3_compare import compare  # noqa: E402

MODEL = ROOT / "models" / "qwen3.8-27b-v2.ecqf"
TOKDIR = ROOT / "sidecars" / "qwen3.8-27b"
HERE = Path(__file__).resolve().parent
CARTS = HERE / "work" / "test_cartridges"
WORK = HERE / "work" / "native_check"
OUT = HERE / "results" / "native_stack.json"
TEXT = "The Butterfly rotation keeps the norm of every vector, so stacking two of them"
SETS = {"base": [], "a": ["test_a"], "b": ["test_b"], "a+b": ["test_a", "test_b"], "b+a": ["test_b", "test_a"],
        "a+b+c": ["test_a", "test_b", "test_c"]}
SWAPS = ["a", "a+b", "base", "b+a", "a", "a+b+c", "b", "a+b", "base"]


def paths(names):
    return [CARTS / f"{n}.ecpl" for n in names]


def fresh_cli(label: str, ids_file: Path) -> dict:
    out = WORK / f"fresh_{label}.json"
    cmd = [str(ROOT / "native/build/ectoquant"), "score", "--model", str(MODEL), "--tokenizer-dir", str(TOKDIR),
           "--ids-file", str(ids_file), "--json", str(out)]
    for p in paths(SETS[label]):
        cmd += ["--ecpl", str(p)]
    subprocess.run(cmd, check=True, capture_output=True)
    return json.loads(out.read_text())


def reference(label: str, ids_file: Path) -> dict:
    out = WORK / f"ref_{label}.json"
    cmd = [sys.executable, "-B", str(ROOT / "python/reference_runner.py"), "--model", str(MODEL), "--ids-file",
           str(ids_file), "--score-json", str(out)]
    for p in paths(SETS[label]):
        cmd += ["--ecpl", str(p)]
    subprocess.run(cmd, check=True, capture_output=True)
    return json.loads(out.read_text())


def norm_drift(seed: int = 0) -> dict:
    """Relative change of vector length through the stacked Butterfly stages of test_a + test_b (float32)."""
    import ecqformat as ef

    bm = ef.open_base(MODEL)
    pa = {p.name: p for p in ef.read_ecpl((CARTS / "test_a.ecpl").read_bytes())["plates"]}
    pb = {p.name: p for p in ef.read_ecpl((CARTS / "test_b.ecpl").read_bytes())["plates"]}
    name = sorted(pa)[0]
    d = bm.manifest["modules"][name]
    strides = list(d["phase_strides"])
    th = [np.frombuffer(p.q, dtype=np.int8).astype(np.float32).reshape(len(strides), -1) * np.float32(p.scale)
          for p in (pa[name], pb[name])]
    rng = np.random.default_rng(seed)
    x = rng.standard_normal((64, d["in"])).astype(np.float32)
    y = x.copy()
    for t in th:
        for k, s in enumerate(strides):
            v = y.reshape(64, -1, 2, s)
            a, b = v[:, :, 0, :].copy(), v[:, :, 1, :].copy()
            ang = t[k].reshape(-1, s)
            c, sn = np.cos(ang), np.sin(ang)
            v[:, :, 0, :], v[:, :, 1, :] = c * a - sn * b, sn * a + c * b
            y = v.reshape(64, -1)
    rel = np.abs(np.linalg.norm(y, axis=1) / np.linalg.norm(x, axis=1) - 1.0)
    return {"module": name, "vectors": 64, "max_relative_norm_change": float(rel.max()),
            "mean_relative_norm_change": float(rel.mean())}


def main() -> int:
    WORK.mkdir(parents=True, exist_ok=True)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    report = {"model": MODEL.name, "text": TEXT, "sets": {k: [p + ".ecpl" for p in v] for k, v in SETS.items()}}
    ok = True
    t0 = time.perf_counter()
    with Native(MODEL, TOKDIR) as n:
        report["load_seconds"] = round(time.perf_counter() - t0, 2)
        ids = n.tokenize(TEXT)
        ids_file = WORK / "stack_ids.txt"
        ids_file.write_text(" ".join(map(str, ids)))
        base0 = n.score_ids(ids)["top10"]
        live, swap_ms = {}, []
        for label in SWAPS:
            t = time.perf_counter()
            n.set_cartridges(paths(SETS[label]))
            swap_ms.append((time.perf_counter() - t) * 1000)
            live.setdefault(label, []).append(n.score_ids(ids)["top10"])
        report["swaps"] = SWAPS
        report["swap_ms_median"] = round(float(np.median(swap_ms)), 1)
        report["swap_ms_max"] = round(float(np.max(swap_ms)), 1)
    same_live = all(r == runs[0] for runs in live.values() for r in runs)
    same_base = live["base"][0] == base0
    report["repeat_sets_identical"] = same_live
    report["base_after_swaps_identical"] = same_base
    ok &= same_live and same_base
    print(f"loaded once in {report['load_seconds']} s; {len(SWAPS)} swaps, median {report['swap_ms_median']} ms, "
          f"max {report['swap_ms_max']} ms")
    print(f"same set, same logits after any swaps: {'PASS' if same_live else 'FAIL'}; "
          f"base after clearing equals the first base pass: {'PASS' if same_base else 'FAIL'}")

    report["fresh"], report["reference"] = {}, {}
    for label in SETS:
        fresh = fresh_cli(label, ids_file)["top10"]
        eq = fresh == live[label][0]
        report["fresh"][label] = eq
        ok &= eq
        ref = compare({"top10": live[label][0]}, reference(label, ids_file))
        good = ref["max_abs_logit_diff_top10"] < 1e-2 and ref["top1_agree"] == ref["positions"]
        report["reference"][label] = ref
        ok &= good
        print(f"{label:6s} live == fresh process: {'PASS' if eq else 'FAIL'}; vs MLX reference: top-1 "
              f"{ref['top1_agree']}/{ref['positions']}, max |logit diff| {ref['max_abs_logit_diff_top10']:.1e} "
              f"{'PASS' if good else 'FAIL'}")
    order = compare({"top10": live["a+b"][0]}, {"top10": live["b+a"][0]})
    report["order_effect"] = order
    ok &= order["max_abs_logit_diff_top10"] > 1e-3
    print(f"order matters: a + b vs b + a differ by up to {order['max_abs_logit_diff_top10']:.3f} in the top-10 logits")
    nd = norm_drift()
    report["norm_drift"] = nd
    ok &= nd["max_relative_norm_change"] < 1e-5
    print(f"norm through a + b ({nd['vectors']} random vectors): max relative change {nd['max_relative_norm_change']:.1e}")
    report["pass"] = bool(ok)
    OUT.write_text(json.dumps(report, indent=1))
    print(f"\nnative stack and swap {'PASS' if ok else 'FAIL'} ({OUT.relative_to(ROOT)})")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
