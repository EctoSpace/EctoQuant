#!/usr/bin/env python3
"""Write a small, spec-valid synthetic .ecqf with the 27B model's qlinear input widths.

The 27B base is about 14 GB and not every machine has it. This file reproduces what a kernel sees from it: input
widths 5120, 6144 and 17408, Hadamard block 1024 (choose_block_size caps at 1024), plate strides [64, 1], group size
128, 3-bit and 4-bit packing, and an lm_head without a plate. Output widths are reduced so the file stays a few MB,
and the weights are random, so it tests geometry handling and kernel math, not model quality. Layer 3 stores nonzero
plates (theta in plus or minus 0.3) so the file plate path runs; the other layers store zero plates like a released base.

  python -B python/tests/make_synth_ecqf.py --out SYNTH.ecqf [--seed 27]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

sys.dont_write_bytecode = True
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "python"))
import ecqformat as ef  # noqa: E402

HIDDEN, INTER, ATTN_OUT = 5120, 17408, 6144
GROUP, BLOCK, STRIDES = 128, 1024, [64, 1]
# (name, layer, bits, out, in, rademacher seed); in widths are the 27B ones, out widths are reduced.
MODULES = [
    ("model.layers.0.linear_attn.in_proj_qkv", 0, 4, 1024, HIDDEN, 0),
    ("model.layers.0.linear_attn.out_proj", 0, 4, 512, ATTN_OUT, 1),
    ("model.layers.0.mlp.down_proj", 0, 4, 512, INTER, 2),
    ("model.layers.1.linear_attn.out_proj", 1, 3, 512, ATTN_OUT, 1),
    ("model.layers.3.self_attn.q_proj", 3, 3, 1024, HIDDEN, 1),
    ("model.layers.3.self_attn.k_proj", 3, 3, 1024, HIDDEN, 1),
    ("model.layers.3.mlp.down_proj", 3, 3, 512, INTER, 2),
    ("lm_head", None, 4, 2048, HIDDEN, 3),
]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--seed", type=int, default=27)
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)

    blobs: list[tuple[str, str, list[int], bytes]] = []
    modules: dict = {}
    masks: dict[tuple[int, int], str] = {}
    for name, layer, bits, out, inw, seed in MODULES:
        words = inw // 8 if bits == 4 else 3 * inw // 32
        qw = rng.integers(0, 2**32, size=(out, words), dtype=np.uint64).astype(np.uint32)
        sc = rng.uniform(0.002, 0.02, size=(out, inw // GROUP)).astype(np.float16)
        zr = (-sc.astype(np.float32) * ((1 << bits) - 1) / 2 * rng.uniform(0.8, 1.2, size=sc.shape)).astype(np.float16)
        blobs += [(f"{name}.qweight", "u32", [out, words], qw.tobytes()),
                  (f"{name}.scales", "f16", [out, inw // GROUP], sc.tobytes()),
                  (f"{name}.zeros", "f16", [out, inw // GROUP], zr.tobytes())]
        has_plate = layer is not None
        if has_plate:
            blobs.append((f"{name}.phase_theta", "f32", [len(STRIDES), inw // 2],
                          (rng.uniform(-0.3, 0.3, size=(len(STRIDES), inw // 2)) if layer == 3 else np.zeros((len(STRIDES), inw // 2))).astype(np.float32).tobytes()))
        if (inw, seed) not in masks:
            tname = f"rademacher.{inw}.{seed}"
            masks[(inw, seed)] = tname
            blobs.append((tname, "u8", [(inw + 7) // 8], rng.integers(0, 256, size=(inw + 7) // 8, dtype=np.uint8).tobytes()))
        modules[name] = {"type": "qlinear", "out": out, "in": inw, "bits": bits, "group_size": GROUP, "block_size": BLOCK,
                         "rademacher_seed": seed, "layer": layer, "qweight": f"{name}.qweight", "scales": f"{name}.scales",
                         "zeros": f"{name}.zeros", "phase_theta": f"{name}.phase_theta" if has_plate else None,
                         "phase_strides": STRIDES if has_plate else []}

    tensors: dict = {}
    data = bytearray()
    off = ef.HEADER_SIZE
    for tname, dt, shape, raw in blobs:
        tensors[tname] = {"dtype": dt, "shape": shape, "offset": off, "nbytes": len(raw)}
        data += raw + bytes(ef.pad128(len(raw)))
        off += len(raw) + ef.pad128(len(raw))
    data_end = off
    manifest = {
        "format": "ecqf-synthetic-test",
        "version": 1,
        "architecture": "synthetic: 27B qlinear input widths, reduced output widths, random weights",
        "model_id": "synthetic-27b-geometry",
        "text_config": {"num_hidden_layers": 4, "hidden_size": HIDDEN, "intermediate_size": INTER,
                        "vocab_size": 2048, "num_attention_heads": 24, "num_key_value_heads": 4, "head_dim": 256,
                        "layer_types": ["linear_attention"] * 3 + ["full_attention"]},
        "rademacher": [{"dim": d, "seed": s, "tensor": t} for (d, s), t in sorted(masks.items())],
        "modules": modules,
        "tensors": tensors,
        "ecqf": {"synthetic": True, "generator": "python/tests/make_synth_ecqf.py", "seed": a.seed},
    }
    mbytes = json.dumps(manifest, separators=(",", ":")).encode("utf-8")
    file_size = data_end + len(mbytes) + ef.pad128(len(mbytes))
    header = ef.pack_ecqf_header(len(tensors), data_end, len(mbytes), file_size, ef.tensor_table_sha256(tensors),
                                 hashlib.sha256(mbytes).digest(), flags=0)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    with open(a.out, "wb") as f:
        f.write(header + bytes(data) + mbytes + bytes(ef.pad128(len(mbytes))))
    bm = ef.open_base(a.out)
    assert bm.fingerprint == ef.tensor_table_sha256(bm.manifest["tensors"]) and bm.header["file_size"] == file_size
    print(f"wrote {a.out.name}: {file_size} bytes, {len(tensors)} tensors, {len(modules)} qlinear, "
          f"fingerprint {bm.fingerprint.hex()[:16]}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
