#!/usr/bin/env python3
"""Table of experiments/qwen4/results/*.json with bits per weight and whole-model size estimates.

Size model (all numbers from the checkpoint index, no guesses):
  body      quantized modules of quant_eval.py (experts, shared expert, DeltaNet qkv/z/out, attention q/k/v/o):
            bits + 32 / group bits per weight (one 16-bit scale and one 16-bit offset per group)
  kept      every other text-model tensor except embeddings, lm_head and the n-gram table, at BF16
  embed     embed_tokens + lm_head at BF16
  ngram     the layer-1 n-gram table: BF16, or ngram_bits + 32 / ngram_group
MTP head and vision encoder are left out (separate sidecars, as for the 27B).

  python3 -B experiments/qwen4/summarize.py
"""

import json
import re
import struct
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
HF = ROOT / "models/qwen4-35b-a3b-hf"
RES = ROOT / "experiments/qwen4/results"
BODY = ("linear_attn.in_proj_qkv", "linear_attn.in_proj_z", "linear_attn.out_proj", "self_attn.q_proj",
        "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj", "mlp.shared_expert.gate_proj",
        "mlp.shared_expert.up_proj", "mlp.shared_expert.down_proj", "mlp.experts.gate_up_proj", "mlp.experts.down_proj")


def counts():
    wmap = json.loads((HF / "model.safetensors.index.json").read_text())["weight_map"]
    c = {"body": 0, "kept": 0, "embed": 0, "ngram": 0}
    headers = {}
    for k, f in wmap.items():
        if not k.startswith("model.language_model.") and k != "lm_head.weight":
            continue
        if f not in headers:
            with open(HF / f, "rb") as fh:
                n = struct.unpack("<Q", fh.read(8))[0]
                headers[f] = json.loads(fh.read(n))
        m = headers[f][k]
        if m["dtype"] != "BF16":
            continue
        n = 1
        for d in m["shape"]:
            n *= d
        if "ngram_embedding.shard_" in k:
            c["ngram"] += n
        elif k in ("lm_head.weight", "model.language_model.embed_tokens.weight"):
            c["embed"] += n
        elif any(re.search(r"\." + re.escape(b) + r"(\.weight)?$", k) for b in BODY):
            c["body"] += n
        else:
            c["kept"] += n
    return c


def main():
    c = counts()
    GiB = 2 ** 30
    rows = []
    for p in sorted(RES.glob("*.json")):
        r = json.loads(p.read_text())
        bpw = r["bits"] + 32 / r["group"]
        nb = (r["ngram_bits"] + 32 / r["ngram_group"]) if r.get("ngram_bits") else 16
        run_gib = (c["body"] * bpw + (c["kept"] + c["embed"]) * 16) / 8 / GiB
        ngram_gib = c["ngram"] * nb / 8 / GiB
        rows.append((r["name"], r["method"] + "/" + r.get("grid", "zp" if r["method"] != "mlx" else "mlx_bf16"), r["bits"], r["group"], bpw, r.get("ngram_bits") or 16, r["ppl"],
                     r["ppl_ratio"], r["kl_per_token"], r["top1_agree"], run_gib, ngram_gib))
    print(f"parameters: body {c['body']/1e9:.2f}B, kept BF16 {c['kept']/1e9:.3f}B, embed+head {c['embed']/1e9:.2f}B, "
          f"n-gram {c['ngram']/1e9:.2f}B")
    hdr = "| run | method | bits | group | body bpw | n-gram bits | PPL | PPL / ref | KL per token | top-1 agree | core GiB | n-gram GiB |"
    print(hdr)
    print("|---" * 12 + "|")
    for r in rows:
        print(f"| {r[0]} | {r[1]} | {r[2]} | {r[3]} | {r[4]:.2f} | {r[5]} | {r[6]:.4f} | {r[7]:.4f} | {r[8]:.4f} | "
              f"{100 * r[9]:.1f}% | {r[10]:.2f} | {r[11]:.2f} |")

if __name__ == "__main__":
    main()
