#!/usr/bin/env python3
"""Smoke checks before the probe: (1) W_eff dequantization matches the runner's QLinear, with and without a plate;
(2) MLX gives finite nonzero gradients for theta and x through quantized_matmul + hadamard_transform;
(3) writes a dummy dense MLP cartridge (layers 52 to 63) to check native/inspect acceptance of a plate subset.

  python3 -B experiments/sct_probe/smoke.py
"""

from __future__ import annotations

import mlx.core as mx
import numpy as np

import common as C
import reference_runner as rr


def main() -> int:
    w = rr.FileWeights(C.MODEL)
    rng = np.random.default_rng(0)
    ok = True
    for name in ("model.layers.12.mlp.gate_proj", "model.layers.12.mlp.down_proj"):
        d = w.manifest["modules"][name]
        ql = w.linear(name)
        x = rng.standard_normal((8, d["in"])).astype(np.float32)
        signs = w.signs(d["in"], d["rademacher_seed"])
        Wq = C.dequant_stored(w, name)
        for th in (None, (rng.standard_normal((len(d["phase_strides"]), d["in"] // 2)) * 0.05).astype(np.float32)):
            ql.theta = None if th is None else mx.array(th)
            y1 = np.array(ql(mx.array(x)))
            We = C.stored_to_eff(Wq.astype(np.float64), signs, d["block_size"], th, d["phase_strides"])
            y2 = x.astype(np.float64) @ We.T
            err = np.abs(y1 - y2).max() / np.abs(y2).max()
            good = err < 1e-4
            ok &= good
            print(f"W_eff check {name:34s} theta={'rand' if th is not None else 'zero'}  max rel err {err:.2e}  {'PASS' if good else 'FAIL'}")
        back = C.eff_to_stored(C.stored_to_eff(Wq.astype(np.float64), signs, d["block_size"]), signs, d["block_size"])
        print(f"  round trip stored -> eff -> stored max abs err {np.abs(back - Wq).max():.2e}")

    name = "model.layers.60.mlp.gate_proj"
    d = w.manifest["modules"][name]
    ql = w.linear(name)
    x0 = mx.array(rng.standard_normal((4, d["in"])).astype(np.float32))
    r = mx.array(rng.standard_normal((4, d["out"])).astype(np.float32))
    th0 = mx.zeros((len(d["phase_strides"]), d["in"] // 2))

    def loss(th, x):
        ql.theta = th
        return mx.sum(ql(x) * r)

    gth, gx = mx.grad(loss, argnums=(0, 1))(th0, x0)
    gth, gx = np.array(gth), np.array(gx)
    g_ok = np.isfinite(gth).all() and np.isfinite(gx).all() and np.abs(gth).max() > 0 and np.abs(gx).max() > 0
    eps = 1e-3
    k = int(np.argmax(np.abs(gth[1])))
    tp = np.zeros(th0.shape, np.float32)
    tp[1, k] = eps
    fd = (float(loss(mx.array(tp), x0)) - float(loss(mx.array(-tp), x0))) / (2 * eps)
    print(f"grad theta max {np.abs(gth).max():.3e}, grad x max {np.abs(gx).max():.3e}, finite+nonzero {g_ok}; "
          f"finite difference at theta[1,{k}]: autodiff {gth[1, k]:.4f} vs fd {fd:.4f}")
    ok &= bool(g_ok) and abs(fd - gth[1, k]) < 0.05 * abs(gth[1, k]) + 1e-2

    plates = []
    for li in range(52, 64):
        for m in C.MLP:
            nm = f"model.layers.{li}.mlp.{m}"
            dd = w.manifest["modules"][nm]
            S, half = len(dd["phase_strides"]), dd["in"] // 2
            q = rng.integers(-127, 128, size=S * half).astype(np.int8)
            plates.append(C.ef.Plate(nm, list(dd["phase_strides"]), half, 0.02 / 127.0, q.tobytes()))
    blob = C.ef.build_ecpl(plates, w.bm.fingerprint, {"name": "smoke-dense-mlp-52-63"})
    C.WORK.mkdir(parents=True, exist_ok=True)
    (C.WORK / "smoke_dense.ecpl").write_bytes(blob)
    print(f"dummy dense cartridge: {len(plates)} plates, {len(blob):,} bytes ({len(blob) / 1024:.1f} KiB) -> work/smoke_dense.ecpl")
    print("SMOKE", "PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
