#!/usr/bin/env python3
"""Convert the BF16 Qwen/Qwen4-35B-A3B checkpoint into an EctoQuant v3 file (text model; MTP head and vision
encoder are left for sidecars).

Recipe (measured in Qwen4-35B-EctoQuant-Research.md, run mlx4_g64_ngram4: PPL 8.018 vs BF16 7.882 on 32 windows):
  body     routed experts (split into gate/up/down), shared expert, DeltaNet in_proj_qkv / in_proj_z / out_proj,
           attention q/k/v/o: 4-bit affine, group 64 (MLX layout)
  n-gram   layer-1 hashed n-gram table (128 shards concatenated): 4-bit affine, group 128
  rest     router, shared-expert gate, DeltaNet a/b/conv/A_log/dt_bias/norm, indexer, all norms, hyper-connection
           weights, PLE projections and conv, embed_tokens, lm_head: stored as in the checkpoint (BF16, I64 buffers)

  python3 -B experiments/qwen4/convert_qwen4.py --out models/qwen4-35b-a3b.ecqf
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
import struct
import sys
import time
from pathlib import Path

import mlx.core as mx
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ecq4_format as E  # noqa: E402
import ecq_quant  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
HF = ROOT / "models/qwen4-35b-a3b-hf"
PFX = "model.language_model."
QUANT = ("linear_attn.in_proj_qkv.weight", "linear_attn.in_proj_z.weight", "linear_attn.out_proj.weight",
         "self_attn.q_proj.weight", "self_attn.k_proj.weight", "self_attn.v_proj.weight", "self_attn.o_proj.weight",
         "mlp.shared_expert.gate_proj.weight", "mlp.shared_expert.up_proj.weight", "mlp.shared_expert.down_proj.weight")


class Src:
    def __init__(self):
        self.wmap = json.loads((HF / "model.safetensors.index.json").read_text())["weight_map"]
        self.hdr = {}

    def get(self, key):
        f = self.wmap[key]
        if f not in self.hdr:
            with open(HF / f, "rb") as fh:
                n = struct.unpack("<Q", fh.read(8))[0]
                self.hdr[f] = (8 + n, json.loads(fh.read(n)))
        base, h = self.hdr[f]
        m = h[key]
        a, b = m["data_offsets"]
        dt = {"BF16": np.uint16, "F32": np.float32, "I64": np.int64}[m["dtype"]]
        return np.memmap(HF / f, dtype=dt, mode="r", offset=base + a, shape=tuple(m["shape"])), m["dtype"]


QUANTIZER = {"kind": "ecq"}


def quant(w_u16: np.ndarray, group: int, bits: int):
    w = mx.array(np.ascontiguousarray(w_u16)).view(mx.bfloat16)
    if QUANTIZER["kind"] == "ecq":
        q, s, b = ecq_quant.quantize(w, group, bits)
    else:
        q, s, b = mx.quantize(w, group_size=group, bits=bits)
    mx.eval(q, s, b)
    return np.array(q), np.array(s.view(mx.uint16)), np.array(b.view(mx.uint16))


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "models/qwen4-35b-a3b.ecqf"))
    ap.add_argument("--bits", type=int, default=4)
    ap.add_argument("--group", type=int, default=64)
    ap.add_argument("--ngram-bits", type=int, default=4)
    ap.add_argument("--ngram-group", type=int, default=128)
    ap.add_argument("--quantizer", choices=["ecq", "mlx"], default="ecq")
    a = ap.parse_args()
    QUANTIZER["kind"] = a.quantizer
    out = Path(a.out)
    src = Src()
    cfg = json.loads((HF / "config.json").read_text())
    tcfg = cfg["text_config"]
    keys = [k for k in src.wmap if (k.startswith(PFX) or k == "lm_head.weight")]
    shard_keys = sorted([k for k in keys if "ngram_embedding.shard_" in k],
                        key=lambda k: int(k.split("shard_")[1].split(".")[0]))
    keys = [k for k in keys if "ngram_embedding.shard_" not in k]
    w = E.Writer(out)
    quantized = {}
    t0 = time.time()

    def name_of(k):
        return k[len(PFX):] if k.startswith(PFX) else k

    def put_q(name, arr, group, bits):
        q, s, b = quant(arr, group, bits)
        w.add(name + ".q", q, "u32")
        w.add(name + ".scales", s, "bf16")
        w.add(name + ".biases", b, "bf16")
        quantized[name] = {"bits": bits, "group": group}

    for i, k in enumerate(sorted(keys, key=lambda k: [int(t) if t.isdigit() else t for t in re.split(r"(\d+)", k)])):
        arr, dt = src.get(k)
        n = name_of(k)
        if n.endswith("mlp.experts.gate_up_proj"):
            base = n[: -len("experts.gate_up_proj")] + "switch_mlp."
            mid = arr.shape[1] // 2
            put_q(base + "gate_proj", arr[:, :mid, :], a.group, a.bits)
            put_q(base + "up_proj", arr[:, mid:, :], a.group, a.bits)
        elif n.endswith("mlp.experts.down_proj"):
            put_q(n[: -len("experts.down_proj")] + "switch_mlp.down_proj", arr, a.group, a.bits)
        elif any(n.endswith(s) for s in QUANT):
            put_q(n[: -len(".weight")], arr, a.group, a.bits)
        else:
            w.add(n, np.array(arr), {"BF16": "bf16", "F32": "f32", "I64": "i64"}[dt])
        if i % 50 == 0:
            print(f"{i:4d}/{len(keys)} {n} {time.time() - t0:6.1f}s", flush=True)

    # n-gram table: concatenate shards in order, quantize per shard, store one tensor
    ng = "layers.1.ple.ple_embedding.ngram_embedding"
    rows = [src.get(k)[0].shape for k in shard_keys]
    R, D = sum(r[0] for r in rows), rows[0][1]
    ss, bs = [], []
    w.begin(ng + ".q", "u32", [R, D * a.ngram_bits // 32])
    for j, k in enumerate(shard_keys):
        arr, _ = src.get(k)
        q, s, b = quant(arr, a.ngram_group, a.ngram_bits)
        w.write(q)
        ss.append(s)
        bs.append(b)
        if j % 16 == 0:
            print(f"n-gram shard {j}/{len(shard_keys)} {time.time() - t0:6.1f}s", flush=True)
    w.end()
    w.add(ng + ".scales", np.concatenate(ss), "bf16")
    w.add(ng + ".biases", np.concatenate(bs), "bf16")
    del ss, bs
    quantized[ng] = {"bits": a.ngram_bits, "group": a.ngram_group}

    side = out.with_suffix("")
    side = side.parent / (side.name + ".sidecars")
    side.mkdir(exist_ok=True)
    pins = {}
    for f in ("tokenizer-compat/tokenizer.json", "tokenizer-compat/chat_template.jinja", "generation_config.json"):
        dst = side / Path(f).name
        shutil.copyfile(HF / f, dst)
        pins[dst.name] = sha(dst)
    manifest = {
        "format": "EctoQuant v3",
        "model": "Qwen/Qwen4-35B-A3B (text)",
        "config": tcfg,
        "recipe": {"quantized": quantized, "body": f"{a.bits}-bit affine g{a.group}",
                   "ngram": f"{a.ngram_bits}-bit affine g{a.ngram_group}", "other": "as checkpoint (BF16)", "quantizer": a.quantizer,
                   "left_out": ["mtp.*", "model.visual.*"]},
        "provenance": {"source": "Qwen/Qwen4-35B-A3B", "source_index_sha256": sha(HF / "model.safetensors.index.json"),
                       "sidecar_sha256": pins, "converter": "experiments/qwen4/convert_qwen4.py",
                       "mlx": mx.__version__ if hasattr(mx, "__version__") else "unknown"},
    }
    w.close(manifest)
    print(json.dumps({"out": str(out), "bytes": out.stat().st_size, "GiB": out.stat().st_size / 2 ** 30,
                      "tensors": len(w.tensors), "seconds": round(time.time() - t0, 1)}))


if __name__ == "__main__":
    main()
