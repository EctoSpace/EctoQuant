#!/usr/bin/env python3
"""Milestone 2: compare the native fused Metal qlinear against the HS-OS v3 numpy reference.

References (all loaded read-only from ./HSOS3, no bytecode written):
  * official `np_qlinear` (float32) from HSOS3/src/hsos_v3/hsos3_format.py
  * an independent float64 recomputation (signs, Sylvester Hadamard, dequant, matmul in f64)
  * for nonzero theta: torch `apply_givens_butterfly` from HSOS3/src/hsos_v2/butterfly_layer.py,
    cross-checked against a numpy transcription of spec section 6

  python3 -B python/tests/m2_compare.py [--model models/qwen3.8-27b-v2.ecqf] [--report reports/m2_compare.json]
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import subprocess
import sys
import time
from pathlib import Path

sys.dont_write_bytecode = True
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "python"))
import ecqformat as ef  # noqa: E402


def load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


H3 = load_module("hsos3_format_ref", ROOT / "HSOS3/src/hsos_v3/hsos3_format.py")


class Reader:
    """Duck-typed stand-in for Hsos3Reader over an .ecqf or .hsos3 (same raw()/f32() contract)."""

    def __init__(self, path: Path) -> None:
        bm = ef.open_base(path)
        self.manifest = bm.manifest
        self.tensors = bm.manifest["tensors"]
        self.mm = np.memmap(path, dtype=np.uint8, mode="r")

    def raw(self, name: str) -> np.ndarray:
        t = self.tensors[name]
        return self.mm[t["offset"]:t["offset"] + t["nbytes"]].view(H3.NP_DTYPES[t["dtype"]]).reshape(t["shape"])

    def f32(self, name: str) -> np.ndarray:
        t = self.tensors[name]
        a = self.raw(name)
        if t["dtype"] == "bf16":
            return (a.astype(np.uint32) << 16).view(np.float32)
        return a.astype(np.float32)


def hadamard64(b: int) -> np.ndarray:
    i = np.arange(b)
    pc = np.zeros((b, b), dtype=np.int64)
    v = i[:, None] & i[None, :]
    while np.any(v):
        pc += v & 1
        v >>= 1
    return np.where(pc % 2 == 0, 1.0, -1.0) / np.sqrt(b)


def butterfly_np64(x: np.ndarray, theta: np.ndarray, strides: list[int]) -> np.ndarray:
    """Spec section 6, transcribed directly (float64)."""
    d = x.shape[-1]
    cur = x.astype(np.float64).copy()
    for k, t in enumerate(strides):
        v = cur.reshape(*cur.shape[:-1], d // (2 * t), 2, t)
        a, b = v[..., 0, :].copy(), v[..., 1, :].copy()
        th = theta[k].astype(np.float64).reshape(d // (2 * t), t)
        c, s = np.cos(th), np.sin(th)
        v[..., 0, :] = c * a - s * b
        v[..., 1, :] = s * a + c * b
        cur = v.reshape(cur.shape)
    return cur


def ref_f64(rd: Reader, desc: dict, x: np.ndarray, theta: np.ndarray | None, rows: slice) -> np.ndarray:
    s = H3.np_signs(rd, desc["in"], desc["rademacher_seed"]).astype(np.float64)
    B = desc["block_size"]
    xs = x.astype(np.float64) * s
    xr = (xs.reshape(-1, desc["in"] // B, B) @ hadamard64(B)).reshape(xs.shape)
    if theta is not None:
        xr = butterfly_np64(xr, theta, desc["phase_strides"])
    w = H3.np_dequant(rd, desc, rows)  # values q*s+z formed in f32 from f16 scale/zero
    words = np.asarray(rd.raw(desc["qweight"])[rows])
    q = H3.np_unpack_3bit(words, desc["in"]) if desc["bits"] == 3 else H3.np_unpack_4bit(words, desc["in"])
    gs = desc["group_size"]
    sc = rd.f32(desc["scales"])[rows].astype(np.float64)
    zz = rd.f32(desc["zeros"])[rows].astype(np.float64)
    w64 = (q.astype(np.float64).reshape(q.shape[0], -1, gs) * sc[..., None] + zz[..., None]).reshape(q.shape[0], -1)
    del w
    return xr @ w64.T


def ref_official(rd: Reader, desc: dict, x: np.ndarray, theta: np.ndarray | None, rows: slice, torch_bf) -> np.ndarray:
    if theta is None:
        return H3.np_qlinear(rd, desc, x, rows)
    import torch

    xr = H3.np_rotate(x.astype(np.float32), H3.np_signs(rd, desc["in"], desc["rademacher_seed"]), desc["block_size"])
    xb = torch_bf.apply_givens_butterfly(torch.from_numpy(xr), torch.from_numpy(theta), tuple(desc["phase_strides"])).numpy()
    return xb @ H3.np_dequant(rd, desc, rows).T


def chunked(fn, out: int, step: int = 16384) -> np.ndarray:
    return np.concatenate([fn(slice(i, min(out, i + step))) for i in range(0, out, step)], axis=-1)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", type=Path, default=ROOT / "models/qwen3.8-27b-v2.ecqf")
    ap.add_argument("--bin", type=Path, default=ROOT / "native/build/ecq_m2")
    ap.add_argument("--work", type=Path, default=ROOT / "reports/m2_work")
    ap.add_argument("--report", type=Path, default=ROOT / "reports/m2_compare.json")
    ap.add_argument("--time-iters", type=int, default=20)
    a = ap.parse_args()

    rd = Reader(a.model)
    mods = rd.manifest["modules"]
    rng = np.random.default_rng(2026)
    a.work.mkdir(parents=True, exist_ok=True)
    plan = [
        ("model.layers.0.linear_attn.in_proj_qkv", 1, False),
        ("model.layers.0.linear_attn.out_proj", 1, False),
        ("model.layers.0.mlp.gate_proj", 1, False),
        ("model.layers.0.mlp.down_proj", 1, False),
        ("model.layers.1.linear_attn.in_proj_qkv", 1, False),
        ("model.layers.1.linear_attn.out_proj", 1, False),
        ("model.layers.3.self_attn.q_proj", 1, False),
        ("model.layers.3.self_attn.k_proj", 1, False),
        ("model.layers.3.self_attn.v_proj", 1, False),
        ("model.layers.3.self_attn.o_proj", 1, False),
        ("model.layers.63.mlp.down_proj", 4, False),
        ("model.layers.3.self_attn.q_proj", 4, False),
        ("model.layers.31.mlp.up_proj", 1, True),
        ("model.layers.31.mlp.down_proj", 1, True),
        ("model.layers.3.self_attn.o_proj", 1, True),
        ("model.layers.5.linear_attn.in_proj_z", 2, True),
        ("lm_head", 1, False),
    ]
    cases, meta = [], []
    for i, (name, nt, with_theta) in enumerate(plan):
        d = mods[name]
        x = rng.standard_normal((nt, d["in"]), dtype=np.float32)
        xf = a.work / f"x{i}.f32"
        x.tofile(xf)
        th = None
        if with_theta:
            th = rng.uniform(-np.pi, np.pi, size=(len(d["phase_strides"]), d["in"] // 2)).astype(np.float32)
            (a.work / f"t{i}.f32").write_bytes(th.tobytes())
        cases.append({"module": name, "x": str(xf), "n_tokens": nt,
                      "theta": str(a.work / f"t{i}.f32") if with_theta else None, "y": str(a.work / f"y{i}.f32")})
        meta.append((name, nt, d, x, th))
    job = {"model": str(a.model), "metallib": str(a.bin.parent / "ectoquant.metallib"), "time_iters": a.time_iters,
           "cases": cases}
    jf = a.work / "job.json"
    jf.write_text(json.dumps(job), encoding="utf-8")
    t0 = time.perf_counter()
    r = subprocess.run([str(a.bin), str(jf)], capture_output=True, text=True)
    print(r.stdout, end="")
    if r.returncode != 0:
        print(r.stderr)
        return 1
    native_s = time.perf_counter() - t0

    torch_bf = load_module("butterfly_ref", ROOT / "HSOS3/src/hsos_v2/butterfly_layer.py")
    results, worst = [], 0.0
    for (name, nt, d, x, th), c in zip(meta, cases):
        y = np.fromfile(c["y"], dtype=np.float32).reshape(nt, d["out"])
        y32 = chunked(lambda rows: ref_official(rd, d, x, th, rows, torch_bf), d["out"])
        y64 = chunked(lambda rows: ref_f64(rd, d, x, th, rows), d["out"])
        rec = {"module": name, "bits": d["bits"], "out": d["out"], "in": d["in"], "n_tokens": nt,
               "theta": "random U(-pi, pi)" if th is not None else "zero (identity)",
               "max_abs_vs_official_f32": float(np.max(np.abs(y - y32))),
               "max_abs_vs_f64": float(np.max(np.abs(y - y64))),
               "official_f32_vs_f64": float(np.max(np.abs(y32 - y64))),
               "max_abs_y": float(np.max(np.abs(y64)))}
        rec["rel_vs_f64"] = rec["max_abs_vs_f64"] / rec["max_abs_y"]
        if th is not None:
            import torch

            xr = H3.np_rotate(x, H3.np_signs(rd, d["in"], d["rademacher_seed"]), d["block_size"])
            tb = torch_bf.apply_givens_butterfly(torch.from_numpy(xr.astype(np.float64)), torch.from_numpy(th.astype(np.float64)),
                                                 tuple(d["phase_strides"])).numpy()
            rec["torch_vs_spec_butterfly"] = float(np.max(np.abs(tb - butterfly_np64(xr, th, d["phase_strides"]))))
        worst = max(worst, rec["max_abs_vs_official_f32"], rec["max_abs_vs_f64"])
        results.append(rec)
        print(f"{name:42s} {d['bits']}b {d['out']:6d}x{d['in']:<5d} t={nt} theta={'rand' if th is not None else 'zero'}  "
              f"max|y| {rec['max_abs_y']:8.3f}  err vs f32 ref {rec['max_abs_vs_official_f32']:.2e}  "
              f"vs f64 {rec['max_abs_vs_f64']:.2e}  (f32 ref vs f64 {rec['official_f32_vs_f64']:.2e})"
              + (f"  torch-vs-spec plate {rec['torch_vs_spec_butterfly']:.1e}" if th is not None else ""))
    ok = worst < 1e-4
    out = {"model": str(a.model), "threshold": 1e-4, "worst_max_abs": worst, "pass": ok, "native_stdout": r.stdout,
           "native_seconds": native_s, "cases": results}
    text = json.dumps(out, indent=1).replace(str(ROOT), ".").replace(str(Path.home()), "~")  # no local absolute paths in reports
    a.report.write_text(text, encoding="utf-8")
    print(f"\nM2 {'PASS' if ok else 'FAIL'}: worst max abs error {worst:.3e} (threshold 1e-4) over {len(results)} cases")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
