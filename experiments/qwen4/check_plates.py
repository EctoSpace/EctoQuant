#!/usr/bin/env python3
"""Checks of Butterfly plates in the Qwen4-35B-A3B MLX runner, with seeded random cartridges (no training).

1. Attaching the plates with no cartridge changes nothing: logits bit-identical to the plain runner.
2. Clearing the cartridges returns the exact base logits; applying a set again gives the same logits as before
   (hot swapping is deterministic and leaves nothing behind).
3. Stacking a cartridge with its own inverse (reversed stages, negated angles) gives the base model back up to
   float32 rounding, which checks that stacking really applies R2(R1(x)); a + b and b + a differ.
4. Rotations keep vector length; decode speed with and without cartridges.

uv run python -B experiments/qwen4/check_plates.py
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import mlx.core as mx
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT / "python"))
import ecqformat as ef  # noqa: E402
import mlx_qwen4 as Q  # noqa: E402
import qwen4_plates as P  # noqa: E402

WORK = HERE / "work" / "plates_check"
OUT = HERE / "results" / "plates_check.json"
TEXT = "The Butterfly rotation keeps the norm of every vector, so stacking two of them"


def random_cartridge(plates: P.Plates, path: Path, seed: int, sd: float, inverse_of: Path | None = None) -> Path:
    rng = np.random.default_rng(seed)
    out = []
    if inverse_of is not None:
        for p in ef.read_ecpl(inverse_of.read_bytes())["plates"]:
            q = np.frombuffer(p.q, dtype=np.int8).reshape(len(p.strides), p.half_dim)
            out.append(ef.Plate(p.name, p.strides[::-1], p.half_dim, p.scale, (-q[::-1]).astype(np.int8).tobytes()))
    else:
        for name, _, _, dim in P.targets(plates.model, P.FIRST_LAYER):
            th = rng.normal(0.0, sd, size=(len(P.STRIDES), dim // 2)).astype(np.float32)
            scale = float(np.abs(th).max()) / 127.0
            q = np.clip(np.rint(th / scale), -127, 127).astype(np.int8)
            out.append(ef.Plate(name, list(P.STRIDES), dim // 2, scale, q.tobytes()))
    path.write_bytes(ef.build_ecpl(out, plates.fp, {"name": path.stem, "kind": "random test cartridge (no training)"}))
    return path


def logits(model, ids) -> mx.array:
    y = model(np.array([ids]))[0].astype(mx.float32)
    mx.eval(y)
    return y


def maxdiff(a, b) -> float:
    return float(mx.abs(a - b).max())


def decode_tps(model, ids, n=32) -> float:
    cache = model.make_cache()
    y = model(np.array([ids]), cache)
    nxt = int(mx.argmax(y[0, -1]).item())
    t = time.perf_counter()
    for _ in range(n):
        y = model(np.array([[nxt]]), cache)
        nxt = int(mx.argmax(y[0, -1]).item())
    return n / (time.perf_counter() - t)


def main() -> int:
    WORK.mkdir(parents=True, exist_ok=True)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    model, rd, secs = Q.load(Q.DEFAULT)
    tok, side = Q.tokenizer(Q.DEFAULT)
    ids = tok.encode(TEXT, add_special_tokens=False).ids
    report = {"model": Q.DEFAULT.name, "load_seconds": round(secs, 1), "tokens": len(ids), "dtype": str(Q.DT)}
    ok = True

    plain = logits(model, ids)
    plates = P.Plates(model, rd)
    plates.model = model
    tg = P.targets(model, P.FIRST_LAYER)
    report["plated_inputs"] = len(tg)
    report["angles_per_cartridge"] = sum(len(P.STRIDES) * d // 2 for *_, d in tg)
    attached = logits(model, ids)
    same = bool(mx.array_equal(plain, attached).item())
    report["attached_no_cartridge_identical"] = same
    ok &= same
    print(f"{len(tg)} plated inputs ({report['angles_per_cartridge']} angles per cartridge); "
          f"attached with no cartridge, logits identical: {'PASS' if same else 'FAIL'}")

    a = random_cartridge(plates, WORK / "test_a.ecpl", 1, 0.05)
    b = random_cartridge(plates, WORK / "test_b.ecpl", 2, 0.05)
    ainv = random_cartridge(plates, WORK / "test_a_inv.ecpl", 0, 0.0, inverse_of=a)
    res, swap_ms = {}, []
    for label, paths in (("a", [a]), ("a+b", [a, b]), ("b+a", [b, a]), ("a+a_inv", [a, ainv]), ("base", []),
                         ("a again", [a]), ("b", [b]), ("base again", [])):
        t = time.perf_counter()
        plates.set(paths)
        swap_ms.append((time.perf_counter() - t) * 1000)
        res[label] = logits(model, ids)
    checks = {
        "cleared_equals_base_exactly": bool(mx.array_equal(res["base"], plain).item())
        and bool(mx.array_equal(res["base again"], plain).item()),
        "same_set_same_logits": bool(mx.array_equal(res["a"], res["a again"]).item()),
    }
    inv = maxdiff(res["a+a_inv"], plain)
    eff = maxdiff(res["a"], plain)
    order = maxdiff(res["a+b"], res["b+a"])
    checks["a_then_inverse_close_to_base"] = inv < 0.05 * eff
    checks["order_matters"] = order > 1e-3
    report.update(checks)
    report.update({"cartridge_effect_max_logit_change": eff, "a_then_inverse_max_logit_diff": inv,
                   "a_plus_b_vs_b_plus_a_max_logit_diff": order,
                   "swap_ms_median": round(float(np.median(swap_ms)), 1), "swap_ms_max": round(float(np.max(swap_ms)), 1)})
    for k, v in checks.items():
        ok &= v
        print(f"{k}: {'PASS' if v else 'FAIL'}")
    print(f"cartridge a moves the logits by up to {eff:.3f}; a then its inverse: {inv:.2e} from base; "
          f"a + b vs b + a: {order:.3f}; swap median {report['swap_ms_median']} ms")

    x = mx.random.normal((64, 2048), key=mx.random.key(0))
    st = plates.read(a)["layers.30.mlp.switch_mlp"] + plates.read(b)["layers.30.mlp.switch_mlp"]
    y = P.butterfly(x, st)
    rel = mx.abs(mx.linalg.norm(y, axis=1) / mx.linalg.norm(x, axis=1) - 1.0)
    report["norm_max_relative_change"] = float(rel.max())
    ok &= report["norm_max_relative_change"] < 1e-5
    print(f"norm through a + b: max relative change {report['norm_max_relative_change']:.1e}")

    chat = Q.chat_ids(side, tok, "Name three prime numbers.", thinking=False)
    plates.set([])
    t0 = decode_tps(model, chat)
    plates.set([a, b])
    t2 = decode_tps(model, chat)
    plates.set([])
    report["decode_tok_per_s_base"], report["decode_tok_per_s_two_cartridges"] = round(t0, 1), round(t2, 1)
    print(f"decode: {t0:.1f} tok/s with no cartridge, {t2:.1f} tok/s with two")
    report["pass"] = bool(ok)
    OUT.write_text(json.dumps(report, indent=1))
    print(f"\nQwen4 plates {'PASS' if ok else 'FAIL'} ({OUT.relative_to(ROOT)})")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
