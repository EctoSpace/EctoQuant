#!/usr/bin/env python3
"""Package the checkpoint's multi-token-prediction (MTP) head as a small sidecar `.ecqf` for the native runner.

Qwen3.8-27B ships a 1-layer MTP head (`mtp.*`, shard 18 of the original BF16 checkpoint) that the HS-OS converter
dropped. This script quantizes its eight linears into the same rotated 4-bit qlinear format the main file uses
(Rademacher signs + blockwise Hadamard, groups of 128, fp16 scale and zero, round-to-nearest with the upstream clip
rule; no Butterfly plate) and writes them, the five norm weights (BF16) and the Rademacher sign masks they need into
a separate `.ecqf`. The main model file is opened read-only and never changed.

The sidecar is bound to one main model: `ecqf.parent_base_fingerprint` holds the main file's fingerprint, and the
native runner refuses a head whose parent fingerprint differs from the loaded model. A wrong or stale head can never
change the output (every drafted token is checked by the main model), only the speed.

  python3 -B experiments/mtp/build_mtp_head.py --model models/qwen3.8-27b-v2.ecqf --out models/qwen3.8-27b-v2.mtp.ecqf
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.dont_write_bytecode = True
sys.path.insert(0, str(ROOT / "python"))
sys.path.insert(0, str(ROOT / "HSOS3/src"))
import ecqformat as ef  # noqa: E402

HF = ROOT / "models/hf_orig"
RESULTS = HERE / "results"
LINEARS = ["fc", "layers.0.self_attn.q_proj", "layers.0.self_attn.k_proj", "layers.0.self_attn.v_proj",
           "layers.0.self_attn.o_proj", "layers.0.mlp.gate_proj", "layers.0.mlp.up_proj", "layers.0.mlp.down_proj"]
NORMS = ["pre_fc_norm_embedding", "pre_fc_norm_hidden", "layers.0.input_layernorm", "layers.0.post_attention_layernorm",
         "layers.0.self_attn.q_norm", "layers.0.self_attn.k_norm", "norm"]
BITS = 4
GS = 128


def sign_mask(dim: int, seed: int) -> np.ndarray:
    """Stored Rademacher mask (spec 5.2): u8 [ceil(dim / 8)], LSB first, bit 1 means s[i] = -1."""
    from hsos_v2.butterfly_layer import get_rademacher_signs

    s = get_rademacher_signs(dim, seed).numpy()
    return np.packbits((s < 0).astype(np.uint8), bitorder="little")


def load_mtp() -> dict:
    from safetensors import safe_open

    idx = json.loads((HF / "model.safetensors.index.json").read_text())["weight_map"]
    out = {}
    for k in sorted(k for k in idx if k.startswith("mtp.")):
        with safe_open(str(HF / idx[k]), framework="pt") as f:
            out[k[len("mtp."):]] = f.get_tensor(k)
    return out


def main() -> int:
    import torch
    from hsos_v3.shared_dict import QuantMat

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", type=Path, default=ROOT / "models/qwen3.8-27b-v2.ecqf")
    ap.add_argument("--out", type=Path, default=ROOT / "models/qwen3.8-27b-v2.mtp.ecqf")
    a = ap.parse_args()
    if a.out.exists():
        raise SystemExit(f"refusing to overwrite {a.out}")
    base = ef.open_base(a.model)
    with open(a.model, "rb") as f:
        for r in base.manifest["rademacher"][:4]:
            t = base.manifest["tensors"][r["tensor"]]
            f.seek(t["offset"])
            stored = np.frombuffer(f.read(t["nbytes"]), dtype=np.uint8)
            if not np.array_equal(stored, sign_mask(r["dim"], r["seed"])):
                raise SystemExit(f"sign generator does not reproduce {r['tensor']} of the main file")
    t0 = time.time()
    P = load_mtp()
    missing = [n for n in LINEARS if n + ".weight" not in P] + [n for n in NORMS if n + ".weight" not in P]
    if missing:
        raise SystemExit(f"MTP tensors missing from the checkpoint: {missing}")
    torch.set_num_threads(8)
    arrays: dict[str, tuple[str, np.ndarray]] = {}
    modules: dict[str, dict] = {}
    signs_needed: set[tuple[int, int]] = set()
    report = {}
    for n in LINEARS:
        w = P[n + ".weight"].float()
        qm = QuantMat.from_float(w, None, BITS, GS, method="rtn")
        name = "mtp." + n
        rel = float(((qm.dequant_dense() - w) ** 2).sum() / (w ** 2).sum())
        report[name] = {"out": int(w.shape[0]), "in": int(w.shape[1]), "block": int(qm.block), "seed": int(qm.seed),
                        "rel_mse": rel}
        print(f"{name:36s} {tuple(w.shape)} block {qm.block} seed {qm.seed} rel MSE {rel:.3e}", flush=True)
        arrays[name + ".qweight"] = ("u32", qm.qweight.numpy().view(np.uint32))
        arrays[name + ".scales"] = ("f16", qm.scales.numpy().astype(np.float16))
        arrays[name + ".zeros"] = ("f16", qm.zeros.numpy().astype(np.float16))
        modules[name] = {"type": "qlinear", "out": int(w.shape[0]), "in": int(w.shape[1]), "bits": BITS, "group_size": GS,
                         "block_size": int(qm.block), "rademacher_seed": int(qm.seed), "layer": 0,
                         "qweight": name + ".qweight", "scales": name + ".scales", "zeros": name + ".zeros",
                         "phase_theta": None, "phase_strides": []}
        signs_needed.add((int(w.shape[1]), int(qm.seed)))
    for n in NORMS:
        t = P[n + ".weight"]
        if t.dtype != torch.bfloat16:
            raise SystemExit(f"{n}: expected BF16, found {t.dtype}")
        arrays["mtp." + n + ".weight"] = ("bf16", t.contiguous().view(torch.int16).numpy().view(np.uint16))
        modules["mtp." + n + ".weight"] = {"type": "dense", "tensor": "mtp." + n + ".weight"}  # same schema as the main file
    rad = []
    for dim, seed in sorted(signs_needed):
        tn = f"rademacher.{dim}.{seed}"
        arrays[tn] = ("u8", sign_mask(dim, seed))
        rad.append({"dim": dim, "seed": seed, "tensor": tn})

    tensors, off = {}, ef.HEADER_SIZE
    for k in sorted(arrays):
        dt, arr = arrays[k]
        blob = np.ascontiguousarray(arr).tobytes()
        tensors[k] = {"dtype": dt, "shape": list(arr.shape), "offset": off, "nbytes": len(blob),
                      "sha256": hashlib.sha256(blob).hexdigest()}
        off += len(blob) + ef.pad128(len(blob))
    data_end = off
    fp = ef.tensor_table_sha256(tensors)
    manifest = {"format": "ecqf-mtp-head", "version": 1, "modules": modules, "tensors": tensors, "rademacher": rad,
                "mtp": {"wiring": "fc(concat[rms1p(embed(t+1), pre_fc_norm_embedding), rms1p(rms1p(h_t, model.norm), "
                                  "pre_fc_norm_hidden)]) -> 1 gated full-attention decoder layer -> rms1p(norm) -> main lm_head; "
                                  "rope position t+1, causal over head rows 0..t",
                        "quantization": f"rotated RTN {BITS}-bit, group {GS}, best of 4 Rademacher seeds (HS-OS v3 QuantMat)"},
                "ecqf": {"parent_base_fingerprint": base.manifest["ecqf"]["provenance"]["base_fingerprint"],
                         "parent_file": a.model.name, "built_by": "experiments/mtp/build_mtp_head.py",
                         "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}}
    mb = json.dumps(manifest, separators=(",", ":")).encode("utf-8")
    size = data_end + len(mb)
    size += ef.pad128(size)
    tmp = a.out.with_suffix(".partial")
    with open(tmp, "wb") as fo:
        fo.write(ef.pack_ecqf_header(len(tensors), data_end, len(mb), size, fp, hashlib.sha256(mb).digest(), flags=0))
        for k in sorted(arrays):
            blob = np.ascontiguousarray(arrays[k][1]).tobytes()
            fo.seek(tensors[k]["offset"])
            fo.write(blob)
        fo.seek(data_end)
        fo.write(mb)
        fo.write(b"\0" * (size - data_end - len(mb)))
    tmp.replace(a.out)
    res = {"out": a.out.name, "bytes": size, "mib": size / 2**20, "parent_base_fingerprint": manifest["ecqf"]["parent_base_fingerprint"],
           "fingerprint": fp.hex(), "params": int(sum(P[n + ".weight"].numel() for n in LINEARS + NORMS)),
           "seconds": time.time() - t0, "modules": report}
    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / "mtp_head_build.json").write_text(json.dumps(res, indent=1))
    print(json.dumps({k: v for k, v in res.items() if k != "modules"}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
