#!/usr/bin/env python3
"""How much smaller could the shipped .ecqf get with LOSSLESS coding (bit-exact weights, same outputs)?

The stored weights are 3- or 4-bit codes plus an fp16 scale and fp16 zero per group of 128. A lossless entropy coder
(Huffman, ANS) cannot go below the empirical entropy of what it codes, so this measures that floor on a row sample of
every rotated linear:
  H0       entropy of the code values per module (one static table per module)
  H_ctx    entropy of a code given the previous code in the same row (an order-1 context model)
  scales   entropy of the fp16 scale and zero bit patterns per module (H0 of the 16-bit words, and of their byte halves)
CPU only; reads the model file through its memory map.

  python3 -B experiments/lossless/code_entropy.py [--rows 256]
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.dont_write_bytecode = True
sys.path.insert(0, str(ROOT / "experiments/sct_probe"))
sys.path.insert(0, str(ROOT / "HSOS3/src"))
import common as C  # noqa: E402
import reference_runner as rr  # noqa: E402


def entropy(counts: np.ndarray) -> float:
    p = counts[counts > 0] / counts.sum()
    return float(-(p * np.log2(p)).sum())


def main() -> int:
    import torch
    from hsos_v3.shared_dict import unpack_u32

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--rows", type=int, default=256)
    a = ap.parse_args()
    w = rr.FileWeights(C.MODEL)
    rng = np.random.default_rng(0)
    tot = {"weights": 0, "stored_bits": 0.0, "h0_bits": 0.0, "hctx_bits": 0.0, "sz_stored_bits": 0.0, "sz_h0_bits": 0.0}
    rows = []
    for name, d in w.manifest["modules"].items():
        if d.get("type") != "qlinear":
            continue
        out_f, in_f, bits = d["out"], d["in"], d["bits"]
        qw = np.asarray(w.raw(d["qweight"])).view(np.int32).reshape(out_f, -1)
        pick = np.sort(rng.choice(out_f, size=min(a.rows, out_f), replace=False))
        q = unpack_u32(torch.from_numpy(np.ascontiguousarray(qw[pick])), bits, in_f).numpy().astype(np.int64)
        K = 1 << bits
        h0 = entropy(np.bincount(q.ravel(), minlength=K))
        pair = (q[:, :-1] * K + q[:, 1:]).ravel()
        joint = np.bincount(pair, minlength=K * K).reshape(K, K)
        hctx = sum(joint[i].sum() / joint.sum() * entropy(joint[i]) for i in range(K))
        sz = np.concatenate([np.asarray(w.raw(d["scales"])).view(np.uint16).ravel(), np.asarray(w.raw(d["zeros"])).view(np.uint16).ravel()])
        hs = entropy(np.bincount(sz, minlength=65536))
        n = out_f * in_f
        ng = out_f * (in_f // 128)
        tot["weights"] += n
        tot["stored_bits"] += n * bits
        tot["h0_bits"] += n * h0
        tot["hctx_bits"] += n * hctx
        tot["sz_stored_bits"] += 2 * ng * 16
        tot["sz_h0_bits"] += 2 * ng * hs
        rows.append({"module": name, "bits": bits, "h0": h0, "h_ctx": hctx, "scale_zero_h0_of_16": hs})
    gib = lambda b: b / 8 / 2**30
    file_gib = C.MODEL.stat().st_size / 2**30
    lin_stored = gib(tot["stored_bits"] + tot["sz_stored_bits"])
    lin_h0 = gib(tot["h0_bits"] + tot["sz_h0_bits"])
    lin_ctx = gib(tot["hctx_bits"] + tot["sz_h0_bits"])
    res = {"rows_sampled_per_module": a.rows, "modules": len(rows), "weights": tot["weights"],
           "mean_stored_bits_per_weight": tot["stored_bits"] / tot["weights"],
           "mean_h0_bits_per_weight": tot["h0_bits"] / tot["weights"], "mean_hctx_bits_per_weight": tot["hctx_bits"] / tot["weights"],
           "scale_zero_bits_per_weight_stored": tot["sz_stored_bits"] / tot["weights"],
           "scale_zero_bits_per_weight_h0": tot["sz_h0_bits"] / tot["weights"],
           "file_gib": file_gib, "rotated_linear_gib_stored": lin_stored,
           "file_gib_if_entropy_coded_h0": file_gib - lin_stored + lin_h0,
           "file_gib_if_entropy_coded_ctx": file_gib - lin_stored + lin_ctx, "per_module": rows}
    (HERE / "results").mkdir(exist_ok=True)
    C.save_json(HERE / "results/code_entropy.json", res)
    print(json.dumps({k: v for k, v in res.items() if k != "per_module"}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
