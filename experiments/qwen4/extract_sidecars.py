#!/usr/bin/env python3
"""Extract the two parts of Qwen4-35B-A3B that the main .ecqf leaves out, as EctoQuant v3 sidecar files.

  vision.ecqf   model.visual.* (image encoder, 27 blocks, 0.4B parameters): stored as in the checkpoint (BF16)
  mtp.ecqf      mtp.* (multi-token prediction head: one full-attention MoE layer with hyper-connections):
                same recipe as the main body (routed experts split into gate/up/down, shared expert, attention
                q/k/v/o at 4-bit affine g64 with the EctoQuant clip-search quantizer), everything else BF16

Both go to models/qwen4-35b-a3b.sidecars/, next to the tokenizer. preprocessor_config.json is copied too.

  python3 -B experiments/qwen4/extract_sidecars.py
"""

from __future__ import annotations

import json
import re
import shutil
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import convert_qwen4 as C  # noqa: E402
import ecq4_format as E  # noqa: E402
import numpy as np  # noqa: E402

SIDE = C.ROOT / "models/qwen4-35b-a3b.sidecars"
MTP_QUANT = tuple(s for s in C.QUANT if s.startswith(("self_attn", "mlp")))


def natural(k):
    return [int(t) if t.isdigit() else t for t in re.split(r"(\d+)", k)]


def write(out, keys, src, name_of, quantize, model, cfg_key, cfg):
    w = E.Writer(out)
    quantized = {}
    t0 = time.time()

    def put_q(name, arr):
        q, s, b = C.quant(arr, 64, 4)
        w.add(name + ".q", q, "u32")
        w.add(name + ".scales", s, "bf16")
        w.add(name + ".biases", b, "bf16")
        quantized[name] = {"bits": 4, "group": 64}

    for k in sorted(keys, key=natural):
        arr, dt = src.get(k)
        n = name_of(k)
        if quantize and n.endswith("mlp.experts.gate_up_proj"):
            base, mid = n[: -len("experts.gate_up_proj")] + "switch_mlp.", arr.shape[1] // 2
            put_q(base + "gate_proj", arr[:, :mid, :])
            put_q(base + "up_proj", arr[:, mid:, :])
        elif quantize and n.endswith("mlp.experts.down_proj"):
            put_q(n[: -len("experts.down_proj")] + "switch_mlp.down_proj", arr)
        elif quantize and any(n.endswith(s) for s in MTP_QUANT):
            put_q(n[: -len(".weight")], arr)
        else:
            w.add(n, np.array(arr), {"BF16": "bf16", "F32": "f32", "I64": "i64"}[dt])
    w.close({"format": "EctoQuant v3 sidecar", "model": model, "config": {cfg_key: cfg},
             "recipe": {"quantized": quantized, "body": "4-bit affine g64" if quantize else "none",
                        "other": "as checkpoint (BF16)", "quantizer": "ecq" if quantize else None},
             "provenance": {"source": "Qwen/Qwen4-35B-A3B", "source_index_sha256": C.sha(C.HF / "model.safetensors.index.json"),
                            "converter": "experiments/qwen4/extract_sidecars.py"}})
    print(json.dumps({"out": str(out), "MiB": round(out.stat().st_size / 2 ** 20, 1), "tensors": len(w.tensors),
                      "quantized": len(quantized), "seconds": round(time.time() - t0, 1)}), flush=True)


def main():
    src = C.Src()
    cfg = json.loads((C.HF / "config.json").read_text())
    SIDE.mkdir(exist_ok=True)
    vis = [k for k in src.wmap if k.startswith("model.visual.")]
    write(SIDE / "vision.ecqf", vis, src, lambda k: k[len("model.visual."):], False, "Qwen/Qwen4-35B-A3B (vision encoder)",
          "vision_config", cfg["vision_config"])
    mtp = [k for k in src.wmap if k.startswith("mtp.")]
    tc = cfg["text_config"]
    write(SIDE / "mtp.ecqf", mtp, src, lambda k: k[len("mtp."):], True, "Qwen/Qwen4-35B-A3B (MTP head)", "mtp",
          {"mtp": tc.get("mtp"), "mtp_num_hidden_layers": tc.get("mtp_num_hidden_layers")})
    for f in ("preprocessor_config.json", "config.json"):
        shutil.copyfile(C.HF / f, SIDE / f)


if __name__ == "__main__":
    main()
