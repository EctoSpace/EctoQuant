#!/usr/bin/env python3
"""Per-layer check of the MLX Qwen4 implementation against the FP32 transformers reference.

Each MLX layer is built with the ORIGINAL BF16 weights (no quantization), fed the reference input state of window 0
(work/ref/window0_layer_states_f16.npy holds every layer's output; layer 0 gets the embedding) and its output is
compared with the reference output of that layer. A wrong formula shows up as a large error in one layer; float
rounding gives small, similar errors everywhere.

  ECQ_DT=f32 python3 -B experiments/qwen4/check_layers.py
"""

import json
import sys
from pathlib import Path

import mlx.core as mx
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import convert_qwen4 as C  # noqa: E402
import mlx_qwen4 as M  # noqa: E402

ROOT = M.ROOT
WORK = ROOT / "experiments/qwen4/work"


class BF16Table(M.NGramTable):
    def __init__(self, src, prefix, **kw):
        keys = sorted([k for k in src.wmap if k.startswith(prefix + "ngram_embedding.shard_")],
                      key=lambda k: int(k.split("shard_")[1].split(".")[0]))
        self.parts = [src.get(k)[0] for k in keys]
        self.rows = self.parts[0].shape[0]
        for k, v in kw.items():
            setattr(self, k, v)
        self.ctx = self.n - 1

    def lookup(self, rows):
        flat = rows.reshape(-1)
        out = np.empty((flat.size, self.parts[0].shape[1]), np.uint16)
        for i, r in enumerate(flat):
            out[i] = self.parts[r // self.rows][r % self.rows]
        return mx.array(out).view(mx.bfloat16).astype(mx.float32).reshape(*rows.shape[:-1], -1)


def layer_weights(src, i):
    pre = f"{C.PFX}layers.{i}."
    out = []
    for k in src.wmap:
        if not k.startswith(pre) or "ngram_embedding" in k or ".indexer." in k or k.endswith(
                ("layer_multipliers", "ngram_heads_vocab_sizes", "ngram_heads_offsets")):
            continue
        arr, dt = src.get(k)
        x = mx.array(np.array(arr))
        if dt == "BF16":
            x = x.view(mx.bfloat16)
        n = k[len(pre):]
        if n == "mlp.experts.gate_up_proj":
            mid = x.shape[1] // 2
            out += [("mlp.switch_mlp.gate_proj.weight", x[:, :mid]), ("mlp.switch_mlp.up_proj.weight", x[:, mid:])]
            continue
        if n == "mlp.experts.down_proj":
            out.append(("mlp.switch_mlp.down_proj.weight", x))
            continue
        if n.endswith("conv1d.weight"):
            x = x.transpose(0, 2, 1)
        out.append((n, x))
    return out


def main():
    src = C.Src()
    cfg = json.loads((C.HF / "config.json").read_text())["text_config"]
    a = M.A(cfg)
    ref_states = np.load(WORK / "ref/window0_layer_states_f16.npy", mmap_mode="r")
    from tokenizers import Tokenizer
    from datasets import load_dataset
    tok = Tokenizer.from_file(str(C.HF / "tokenizer-compat/tokenizer.json"))
    ds = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")
    ids = np.array([tok.encode("\n\n".join(ds["text"]), add_special_tokens=False).ids[:512]])
    emb, _ = src.get(C.PFX + "embed_tokens.weight")
    e = mx.array(np.array(emb[ids[0]])).view(mx.bfloat16).astype(mx.float32)[None]
    h0 = mx.tile(e, (1, 1, a.hc_count))
    rows = []
    for i in range(a.num_hidden_layers):
        L = M.Layer(a, i)
        L.load_weights(layer_weights(src, i), strict=True)
        if L.has_ple:
            p = f"{C.PFX}layers.{i}.ple.ple_embedding."
            L.ple.table = BF16Table(src, p, mult=np.array(src.get(p + "layer_multipliers")[0]),
                                    sizes=np.array(src.get(p + "ngram_heads_vocab_sizes")[0]),
                                    offsets=np.array(src.get(p + "ngram_heads_offsets")[0]),
                                    eos=a.eos_token_id, n=a.ngram_size, hpn=a.heads_per_ngram)
        hin = h0 if i == 0 else mx.array(np.array(ref_states[i - 1], np.float32))[None]
        out = L(hin, ids, None)
        ref = np.array(ref_states[i], np.float32)
        got = np.array(out[0].astype(mx.float32))
        d_out = np.abs(got - ref).max()
        d_in = hin[0]
        delta_ref = ref - np.array(d_in)
        delta_got = got - np.array(d_in)
        rel = np.linalg.norm(delta_got - delta_ref) / max(np.linalg.norm(delta_ref), 1e-9)
        rows.append({"layer": i, "type": a.layer_types[i], "max_abs": float(d_out), "update_rel_err": float(rel)})
        print(json.dumps(rows[-1]), flush=True)
        del L
    Path(ROOT / "experiments/qwen4/results/check_layers.json").write_text(json.dumps(rows, indent=1))


if __name__ == "__main__":
    main()
