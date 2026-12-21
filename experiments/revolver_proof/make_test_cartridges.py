#!/usr/bin/env python3
"""Make small random .ecpl cartridges bound to the Qwen3.8-27B v2 model, to test stacking and swapping in the native
runner without any training. Angles are seeded Gaussian, so the files are the same on every run.

uv run python -B experiments/revolver_proof/make_test_cartridges.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.dont_write_bytecode = True
sys.path.insert(0, str(ROOT / "python"))
import ecqformat as ef  # noqa: E402

MODEL = ROOT / "models" / "qwen3.8-27b-v2.ecqf"
OUT = Path(__file__).resolve().parent / "work" / "test_cartridges"

# name -> (seed, first layer, last layer, projections, angle standard deviation)
SPECS = {
    "test_a": (1, 54, 63, ("gate_proj", "up_proj", "down_proj"), 0.05),
    "test_b": (2, 54, 63, ("gate_proj", "up_proj", "down_proj"), 0.05),
    "test_c": (3, 50, 57, ("up_proj",), 0.08),  # overlaps test_a and test_b on layers 54 to 57 only
}


def make(bm, name: str, seed: int, first: int, last: int, projs, sd: float) -> Path:
    rng = np.random.default_rng(seed)
    plates = []
    for mod, d in ef.plated_modules(bm.manifest):
        parts = mod.split(".")
        if not (len(parts) >= 5 and parts[1] == "layers" and first <= int(parts[2]) <= last and parts[-1] in projs):
            continue
        S, half = len(d["phase_strides"]), d["in"] // 2
        theta = rng.normal(0.0, sd, size=(S, half)).astype(np.float32)
        scale = float(np.abs(theta).max()) / 127.0
        q = np.clip(np.round(theta / scale), -127, 127).astype(np.int8)
        plates.append(ef.Plate(mod, list(d["phase_strides"]), half, scale, q.tobytes()))
    meta = {"name": name, "kind": "random test cartridge (no training)", "seed": seed, "layers": [first, last],
            "projections": list(projs), "angle_sd": sd}
    out = OUT / f"{name}.ecpl"
    out.write_bytes(ef.build_ecpl(plates, bm.fingerprint, meta))
    return out


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    bm = ef.open_base(MODEL)
    for name, spec in SPECS.items():
        p = make(bm, name, *spec)
        print(f"{p.relative_to(ROOT)}: {len(ef.read_ecpl(p.read_bytes())['plates'])} plates, {p.stat().st_size} bytes")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
