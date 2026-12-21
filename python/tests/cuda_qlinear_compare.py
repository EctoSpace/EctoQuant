#!/usr/bin/env python3
"""CUDA Phase 1: compare the CUDA qlinear (native/cuda, `ecq_cuda qlinear`) against a PyTorch reference.

References:
  * spec_f64 (always, decides pass or fail): float64 PyTorch written from spec/FORMAT_SPEC.md sections 5 and 6, not from
    the kernels. Signs from the stored mask, Sylvester Hadamard built from popcount, the plate by the section 6 reshape,
    and weights unpacked as a little-endian bitstream (column c = bits [b*c, b*c + b) of the row), which is a
    different formulation from the kernels' word arithmetic.
  * official_f32 (only with --hsos-src): the HS-OS v3 numpy reader (np_rotate, np_dequant) and the upstream torch
    `apply_givens_butterfly`, loaded read-only from the given HS-OS source tree, no bytecode written.

Cases are chosen from the manifest, so the same script runs any .ecqf: every qlinear module of one full-attention
layer and of one other layer, with the file's plate (all zero in released bases) and with a random U(-pi, pi) plate,
multi-token cases (5 tokens crosses the matvec's 4-token tile; 8 and 70 tokens run the tiled GEMM, 70 with a ragged
64-token tile), and lm_head.

  python -B python/tests/cuda_qlinear_compare.py --model M.ecqf --report reports/cuda_phase1_9b.json [--hsos-src DIR]
"""

from __future__ import annotations

import argparse
import functools
import importlib.util
import json
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

sys.dont_write_bytecode = True
import numpy as np  # noqa: E402
import torch  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "python"))
import ecqformat as ef  # noqa: E402

THRESHOLD = 1e-4  # max abs error; fixed before any CUDA run (the Metal milestone 2 threshold)
NP_DT = {"u32": np.uint32, "i32": np.int32, "f16": np.float16, "bf16": np.uint16, "f32": np.float32, "i8": np.int8,
         "u8": np.uint8}
torch.set_grad_enabled(False)


class Reader:
    def __init__(self, path: Path) -> None:
        self.base = ef.open_base(path)
        self.manifest = self.base.manifest
        self.tensors = self.manifest["tensors"]
        self.mm = np.memmap(path, dtype=np.uint8, mode="r")

    def raw(self, name: str) -> np.ndarray:
        t = self.tensors[name]
        return self.mm[t["offset"]:t["offset"] + t["nbytes"]].view(NP_DT[t["dtype"]]).reshape(t["shape"])

    def f32(self, name: str) -> np.ndarray:
        t = self.tensors[name]
        a = self.raw(name)
        if t["dtype"] == "bf16":
            return (a.astype(np.uint32) << 16).view(np.float32)
        return a.astype(np.float32)


# ------------------------------------------------------------------------------------------- spec reference (f64)

def spec_signs(rd: Reader, d: dict) -> torch.Tensor:
    mask = np.asarray(rd.raw(f"rademacher.{d['in']}.{d['rademacher_seed']}"))
    i = np.arange(d["in"])
    bit = (mask[i >> 3] >> (i & 7)) & 1
    return torch.from_numpy(1.0 - 2.0 * bit.astype(np.float64))


@functools.lru_cache(maxsize=None)
def spec_hadamard(b: int) -> torch.Tensor:
    i = torch.arange(b, dtype=torch.int64)
    v = i[:, None] & i[None, :]
    pc = torch.zeros_like(v)
    while bool(v.any()):
        pc += v & 1
        v >>= 1
    return torch.where(pc % 2 == 0, 1.0, -1.0).to(torch.float64) / (b ** 0.5)


def spec_plate(x: torch.Tensor, theta: np.ndarray, strides: list[int]) -> torch.Tensor:
    d = x.shape[-1]
    cur = x.clone()
    for k, t in enumerate(strides):
        v = cur.reshape(*cur.shape[:-1], d // (2 * t), 2, t)
        a, b = v[..., 0, :].clone(), v[..., 1, :].clone()
        th = torch.from_numpy(theta[k].astype(np.float32)).reshape(d // (2 * t), t)
        c = torch.cos(th).to(torch.float64)  # spec: cos and sin evaluated in float32
        s = torch.sin(th).to(torch.float64)
        cur = torch.stack([c * a - s * b, s * a + c * b], dim=-2).reshape(cur.shape)
    return cur


def spec_rotate(rd: Reader, d: dict, x: np.ndarray, theta: np.ndarray | None) -> torch.Tensor:
    xs = torch.from_numpy(x.astype(np.float64)) * spec_signs(rd, d)
    B = d["block_size"]
    xr = (xs.reshape(-1, d["in"] // B, B) @ spec_hadamard(B)).reshape(xs.shape)
    if theta is not None and np.any(theta != 0):
        xr = spec_plate(xr, theta, d["phase_strides"])
    return xr


def spec_weights(rd: Reader, d: dict, rows: slice) -> torch.Tensor:
    words = np.ascontiguousarray(rd.raw(d["qweight"])[rows])
    bits, n, gs = d["bits"], d["in"], d["group_size"]
    stream = np.unpackbits(words.view(np.uint8), axis=1, bitorder="little")[:, : bits * n]
    s3 = stream.reshape(words.shape[0], n, bits)
    q = np.zeros((words.shape[0], n), dtype=np.uint8)
    for b in range(bits):
        q |= s3[..., b] << np.uint8(b)
    sc = torch.from_numpy(rd.f32(d["scales"])[rows].astype(np.float64))
    zr = torch.from_numpy(rd.f32(d["zeros"])[rows].astype(np.float64))
    w = torch.from_numpy(q.astype(np.float64)).reshape(q.shape[0], n // gs, gs) * sc[..., None] + zr[..., None]
    return w.reshape(q.shape[0], n)


def spec_qlinear(rd: Reader, d: dict, x: np.ndarray, theta: np.ndarray | None, step: int = 2048) -> np.ndarray:
    xr = spec_rotate(rd, d, x, theta)
    return torch.cat([xr @ spec_weights(rd, d, slice(r, min(d["out"], r + step))).T for r in range(0, d["out"], step)],
                     dim=-1).numpy()


# ------------------------------------------------------------------------------------------- upstream reference

def load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def official_qlinear(up, rd: Reader, d: dict, x: np.ndarray, theta: np.ndarray | None, step: int = 16384) -> np.ndarray:
    H3, BF = up
    xr = H3.np_rotate(x.astype(np.float32), H3.np_signs(rd, d["in"], d["rademacher_seed"]), d["block_size"])
    if theta is not None and np.any(theta != 0):
        xr = BF.apply_givens_butterfly(torch.from_numpy(xr), torch.from_numpy(theta.astype(np.float32)),
                                       tuple(d["phase_strides"])).numpy()
    return np.concatenate([xr @ H3.np_dequant(rd, d, slice(r, min(d["out"], r + step))).T
                           for r in range(0, d["out"], step)], axis=-1)


# ------------------------------------------------------------------------------------------- case plan

def plan_cases(manifest: dict, with_lm_head: bool) -> list[tuple[str, int, bool]]:
    mods = {n: m for n, m in manifest["modules"].items() if m["type"] == "qlinear"}
    by_layer: dict[int, list[str]] = {}
    for n, m in mods.items():
        if m.get("layer") is not None:
            by_layer.setdefault(int(m["layer"]), []).append(n)
    types = manifest.get("text_config", {}).get("layer_types") or []
    full = [i for i, t in enumerate(types) if t == "full_attention" and i in by_layer]
    other = [i for i, t in enumerate(types) if t != "full_attention" and i in by_layer]
    layers = sorted(by_layer)
    first = full[0] if full else layers[0]
    second = other[0] if other else next((i for i in layers if i != first), None)
    plan: list[tuple[str, int, bool]] = []
    for n in sorted(by_layer[first]):
        plan.append((n, 1, False))
        plan.append((n, 1, True))
    if second is not None:
        for n in sorted(by_layer[second]):
            plan.append((n, 1, True))
    plated = [n for n in by_layer[first] if mods[n].get("phase_theta")]
    three = [n for n in plated if mods[n]["bits"] == 3]
    widest = max(plated, key=lambda n: (mods[n]["in"], n)) if plated else None
    if three:
        plan.append((sorted(three)[0], 5, True))
    if widest:
        plan.append((widest, 3, False))
        plan.append((widest, 5, True))
    # The tiled GEMM (8 tokens and up): 70 tokens is one full and one ragged 64 token tile, on every module of both
    # layers with a random plate; 8 tokens is the smallest GEMM call.
    for n in sorted(by_layer[first]) + (sorted(by_layer[second]) if second is not None else []):
        plan.append((n, 70, True))
    if three:
        plan.append((sorted(three)[0], 8, False))
    if with_lm_head:
        heads = [n for n, m in mods.items() if m.get("layer") is None]
        plan += [(n, 1, False) for n in sorted(heads)]
    return list(dict.fromkeys(plan))  # the 3-bit and the widest module can coincide


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", type=Path, required=True)
    ap.add_argument("--bin", type=Path, default=ROOT / "native/cuda/build" / ("ecq_cuda.exe" if sys.platform == "win32" else "ecq_cuda"))
    ap.add_argument("--report", type=Path, required=True)
    ap.add_argument("--work", type=Path, default=None, help="kept scratch folder (default: a temporary one, removed)")
    ap.add_argument("--hsos-src", type=Path, default=None, help="HS-OS source tree with hsos_v2/ and hsos_v3/ (read only)")
    ap.add_argument("--time-iters", type=int, default=50)
    ap.add_argument("--no-lm-head", action="store_true")
    a = ap.parse_args()

    rd = Reader(a.model)
    mods = rd.manifest["modules"]
    up = None
    if a.hsos_src:
        up = (load_module("hsos3_format_ref", a.hsos_src / "hsos_v3/hsos3_format.py"),
              load_module("butterfly_ref", a.hsos_src / "hsos_v2/butterfly_layer.py"))
    rng = np.random.default_rng(2026)
    work = a.work or Path(tempfile.mkdtemp(prefix="ecq_cuda_"))
    work.mkdir(parents=True, exist_ok=True)
    plan = plan_cases(rd.manifest, not a.no_lm_head)

    cases, meta = [], []
    for i, (name, nt, rand) in enumerate(plan):
        d = mods[name]
        x = rng.standard_normal((nt, d["in"]), dtype=np.float32)
        x.tofile(work / f"x{i}.f32")
        th = None
        if rand:
            th = rng.uniform(-np.pi, np.pi, size=(len(d["phase_strides"]), d["in"] // 2)).astype(np.float32)
            th.tofile(work / f"t{i}.f32")
        elif d.get("phase_theta"):
            th = rd.f32(d["phase_theta"]).copy()
        cases.append({"module": name, "x": str(work / f"x{i}.f32"), "n_tokens": nt,
                      "theta": str(work / f"t{i}.f32") if rand else None, "y": str(work / f"y{i}.f32")})
        meta.append((name, nt, rand, d, x, th))
    job = {"model": str(a.model.resolve()), "time_iters": a.time_iters, "cases": cases}
    (work / "job.json").write_text(json.dumps(job), encoding="utf-8")

    t0 = time.perf_counter()
    r = subprocess.run([str(a.bin), "qlinear", str(work / "job.json")], capture_output=True, text=True)
    native_s = time.perf_counter() - t0
    print(r.stdout, end="")
    if r.returncode != 0:
        print(r.stderr, file=sys.stderr)
        return 1

    results, worst = [], 0.0
    t1 = time.perf_counter()
    for (name, nt, rand, d, x, th), c in zip(meta, cases):
        y = np.fromfile(c["y"], dtype=np.float32).reshape(nt, d["out"])
        y64 = spec_qlinear(rd, d, x, th)
        plate_desc = "random U(-pi, pi)" if rand else ("file (all zero)" if th is not None and not np.any(th) else
                                                        "file" if th is not None else "none (no plate)")
        rec = {"module": name, "bits": d["bits"], "out": d["out"], "in": d["in"], "block": d["block_size"],
               "strides": d["phase_strides"], "n_tokens": nt, "plate": plate_desc,
               "finite": bool(np.isfinite(y).all()),
               "max_abs_vs_spec_f64": float(np.max(np.abs(y - y64))),
               "max_abs_y": float(np.max(np.abs(y64)))}
        rec["rel_vs_spec_f64"] = rec["max_abs_vs_spec_f64"] / rec["max_abs_y"]
        if rand:
            rec["plate_effect_max_abs"] = float(np.max(np.abs(y64 - spec_qlinear(rd, d, x, None))))
        if up is not None:
            y32 = official_qlinear(up, rd, d, x, th)
            rec["max_abs_vs_official_f32"] = float(np.max(np.abs(y - y32)))
            rec["official_f32_vs_spec_f64"] = float(np.max(np.abs(y32 - y64)))
        case_worst = rec["max_abs_vs_spec_f64"] if rec["finite"] else float("inf")
        if up is not None:
            case_worst = max(case_worst, rec["max_abs_vs_official_f32"])
        worst = max(worst, case_worst)
        results.append(rec)
        print(f"{name:42s} {d['bits']}b {d['out']:6d}x{d['in']:<5d} t={nt} plate={'rand' if rand else ('none' if th is None else 'file')}  "
              f"max|y| {rec['max_abs_y']:8.3f}  err vs spec f64 {rec['max_abs_vs_spec_f64']:.2e}"
              + (f"  vs official f32 {rec['max_abs_vs_official_f32']:.2e}" if up is not None else "")
              + (f"  plate effect {rec['plate_effect_max_abs']:.2e}" if rand else ""))
    ok = worst < THRESHOLD
    plate_min = min((x["plate_effect_max_abs"] for x in results if "plate_effect_max_abs" in x), default=None)
    out = {"model": a.model.name, "fingerprint": rd.base.fingerprint.hex(), "threshold_max_abs": THRESHOLD,
           "references": ["spec_f64 (PyTorch float64 from spec/FORMAT_SPEC.md)"]
           + (["official_f32 (HS-OS v3 numpy reader + upstream torch apply_givens_butterfly)"] if up else []),
           "worst_max_abs": worst, "min_plate_effect_max_abs": plate_min, "pass": ok, "cases_total": len(results),
           "native_stdout": r.stdout, "native_seconds": round(native_s, 2), "reference_seconds": round(time.perf_counter() - t1, 2),
           "torch": torch.__version__, "cases": results}
    text = json.dumps(out, indent=1)
    for p in sorted({str(ROOT), str(Path.home()), str(work), str(a.model.resolve().parent)}, key=len, reverse=True):
        text = text.replace(p.replace("\\", "\\\\"), ".").replace(p, ".")
    a.report.parent.mkdir(parents=True, exist_ok=True)
    a.report.write_text(text + "\n", encoding="utf-8")
    if a.work is None:
        shutil.rmtree(work, ignore_errors=True)
    effect = f"; smallest plate effect {plate_min:.3e}" if plate_min is not None else "; no plated case"
    print(f"\nCUDA qlinear {'PASS' if ok else 'FAIL'}: worst max abs error {worst:.3e} (threshold {THRESHOLD:g}) over "
          f"{len(results)} cases{effect}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
