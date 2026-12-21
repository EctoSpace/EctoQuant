#!/usr/bin/env python3
"""How much faster could EctoQuant decode with the model's own multi-token-prediction (MTP) head?

Qwen3.8-27B ships a 1-layer MTP head (shard 18: mtp.fc, one full-attention decoder layer, norms; it reuses the main
lm_head). The HS-OS converter dropped it, and stock mlx-lm (0.32.2) drops it when loading this model as well. With
speculative decoding the head drafts token t+2 from the main model's hidden state at t and the embedding of token t+1;
the main model then checks the draft inside the next step, at almost no extra weight traffic. The speed-up is set by
the acceptance rate, which this script measures:

  1. the EctoQuant main model (models/qwen3.8-27b.ecqf, reference runner math) greedily answers a set of prompts and
     keeps its final hidden state at every position;
  2. the MTP head (original BF16 weights) runs teacher-forced over each prompt+answer and predicts every next-next
     token; acceptance = share of answer positions where its argmax equals the main model's greedy token.

The exact wiring of the head is not documented in the checkpoint; the plausible variants (main hidden state before or
after the final norm, concat order [embedding, hidden] or [hidden, embedding]) are all measured, and the right wiring is
the one with high acceptance (a wrong wiring gives near-zero acceptance).

  python3 -B experiments/mtp/mtp_accept.py [--max-tokens 96]

CORRECTION (2026-12-04): mtp_logits starts the head's cache at pos=1, so the causal mask (kpos <= qpos) lets head
row t also attend to row t + 1, which contains the embedding of the token being predicted. The 77.7% in
results/mtp_accept.json is therefore not a clean measurement; it was used only to pick the wiring. The acceptance
measured during real decoding by the native runner (correct mask) is in results/spec_bench_*.json (85.4% and 89.4%).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import types
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.dont_write_bytecode = True
sys.path.insert(0, str(ROOT / "experiments/sct_probe"))
import common as C  # noqa: E402
import reference_runner as rr  # noqa: E402

HF = ROOT / "models/hf_orig"
RESULTS = HERE / "results"
EOS = (248046, 248044)
PROMPTS = [
    "Explain in three short paragraphs why the sky is blue.",
    "Write a Python function that returns the n-th Fibonacci number iteratively, with a docstring.",
    "List five practical tips for keeping a sourdough starter healthy.",
    "Summarize the causes of the French Revolution in about 100 words.",
    "Write a short bash script that counts the lines of every .py file in a directory tree and prints the total.",
    "What is the difference between a process and a thread? Answer for a beginner.",
    "Translate into German: 'The meeting has been moved to Thursday at three o'clock.'",
    "Write a haiku about a lighthouse in winter, then explain its imagery in two sentences.",
]


def mx_():
    import mlx.core as mx
    return mx


class Main(rr.Model):
    def step(self, ids: list[int], c: rr.Cache):
        """Run tokens, return (pre-norm hidden [T, d], logits of the last position)."""
        mx = mx_()
        h = self.w.embed(ids)
        for i, L in enumerate(self.layers):
            xn = rr.rms1p(h, L["in_ln"], self.eps)
            h = h + (self.deltanet(L, xn, i, c) if L["type"] == "linear_attention" else self.attention(L, xn, i, c))
            xn = rr.rms1p(h, L["post_ln"], self.eps)
            h = h + L["down"](rr.silu(L["gate"](xn)) * L["up"](xn))
            mx.eval(h)
        c.pos += len(ids)
        return h, self.lm_head(rr.rms1p(h[-1:], self.norm, self.eps))


def load_mtp() -> dict:
    from safetensors import safe_open

    mx = mx_()
    idx = json.loads((HF / "model.safetensors.index.json").read_text())["weight_map"]
    out = {}
    for k in [k for k in idx if k.startswith("mtp.")]:
        with safe_open(str(HF / idx[k]), framework="pt") as f:
            out[k[len("mtp."):]] = mx.array(f.get_tensor(k).float().numpy())
    return out


def mtp_logits(model: Main, P: dict, H, toks: list[int], hidden_normed: bool, emb_first: bool):
    """Teacher-forced MTP over a sequence: position t uses H[t] and embed(toks[t + 1]); returns logits [T-1, V]."""
    mx = mx_()
    T = len(toks)
    hid = H[:T - 1]
    if hidden_normed:
        hid = rr.rms1p(hid, model.norm, model.eps)
    e = model.w.embed(toks[1:T])
    en = rr.rms1p(e, P["pre_fc_norm_embedding.weight"], model.eps)
    hn = rr.rms1p(hid, P["pre_fc_norm_hidden.weight"], model.eps)
    x = mx.concatenate([en, hn] if emb_first else [hn, en], axis=-1) @ P["fc.weight"].T
    lin = lambda name: (lambda z, w=P[f"layers.0.{name}.weight"]: z @ w.T)
    L = {"q": lin("self_attn.q_proj"), "k": lin("self_attn.k_proj"), "v": lin("self_attn.v_proj"), "o": lin("self_attn.o_proj"),
         "q_norm": P["layers.0.self_attn.q_norm.weight"], "k_norm": P["layers.0.self_attn.k_norm.weight"]}
    c = types.SimpleNamespace(k={0: None}, v={0: None}, pos=1)
    xn = rr.rms1p(x, P["layers.0.input_layernorm.weight"], model.eps)
    x = x + model.attention(L, xn, 0, c)
    xn = rr.rms1p(x, P["layers.0.post_attention_layernorm.weight"], model.eps)
    x = x + lin("mlp.down_proj")(rr.silu(lin("mlp.gate_proj")(xn)) * lin("mlp.up_proj")(xn))
    return model.lm_head(rr.rms1p(x, P["norm.weight"], model.eps))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--max-tokens", type=int, default=96)
    a = ap.parse_args()
    mx = mx_()
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(str(C.TOKDIR), local_files_only=True)
    t0 = time.time()
    model = Main(rr.FileWeights(C.MODEL))
    P = load_mtp()
    n_mtp = sum(int(v.size) for v in P.values())
    print(f"main model + MTP head ({n_mtp / 1e6:.0f} M params) loaded in {time.time() - t0:.0f} s", flush=True)
    variants = [(hn, ef) for hn in (True, False) for ef in (True, False)]
    stats = {f"hidden_{'normed' if hn else 'raw'}__{'emb_first' if ef else 'hidden_first'}": [0, 0] for hn, ef in variants}
    rows = []
    for pi, p in enumerate(PROMPTS):
        text = tok.apply_chat_template([{"role": "user", "content": p}], tokenize=False, add_generation_prompt=True, enable_thinking=False)
        ids = tok(text, add_special_tokens=False)["input_ids"]
        c = rr.Cache(model)
        t1 = time.time()
        h, lg = model.step(ids, c)
        Hs, out = [h], []
        for _ in range(a.max_tokens):
            t = int(mx.argmax(lg[0]).item())
            out.append(t)
            if t in EOS:
                break
            h, lg = model.step([t], c)
            Hs.append(h)
        H = mx.concatenate(Hs, axis=0)
        seq = ids + out
        P0 = len(ids)
        row = {"prompt": p, "answer_tokens": len(out), "gen_seconds": time.time() - t1}
        for (hn, ef), key in zip(variants, stats):
            lgm = mtp_logits(model, P, H, seq[:H.shape[0] + 1] if H.shape[0] + 1 <= len(seq) else seq, hn, ef)
            pred = np.array(mx.argmax(lgm, axis=-1))
            # pred[t] predicts seq[t + 2]; count answer positions t + 2 in [P0 + 1, len(seq) - 1]
            ok = n = 0
            for t in range(len(pred)):
                j = t + 2
                if P0 + 1 <= j < len(seq):
                    n += 1
                    ok += int(pred[t] == seq[j])
            stats[key][0] += ok
            stats[key][1] += n
            row[key] = ok / max(n, 1)
        rows.append(row)
        print(f"prompt {pi}: {len(out)} tokens, " + ", ".join(f"{k} {row[k]:.2f}" for k in stats), flush=True)
    summary = {k: v[0] / max(v[1], 1) for k, v in stats.items()}
    best = max(summary, key=summary.get)
    acc = summary[best]
    # cost model (memory-bound decode): one step reads the main weights once whether it checks 1 or 2 tokens; the draft
    # adds the MTP layer and one more lm_head pass. Bytes from the shipped file + a 4-bit MTP layer.
    w = rr.FileWeights(C.MODEL)
    head_bytes = sum(d["out"] * d["in"] * d["bits"] / 8 + 4 * d["out"] * d["in"] / 128 for n, d in w.manifest["modules"].items() if n == "lm_head")
    model_bytes = C.MODEL.stat().st_size
    mtp_bytes = sum(int(v.size) for k, v in P.items() if v.ndim == 2) * (4 / 8 + 4 / 128)
    step_cost = 1 + (mtp_bytes + head_bytes) / model_bytes
    res = {"acceptance_by_wiring": summary, "best_wiring": best, "acceptance": acc, "positions": stats[best][1],
           "mtp_params": n_mtp, "projected_tokens_per_step": 1 + acc, "projected_step_cost": step_cost,
           "projected_speedup": (1 + acc) / step_cost, "max_tokens": a.max_tokens, "rows": rows,
           "note": "projection assumes decode is weight-bandwidth bound and a 2-token check costs one main-model weight pass"}
    RESULTS.mkdir(parents=True, exist_ok=True)
    C.save_json(RESULTS / "mtp_accept.json", res)
    print(json.dumps({k: res[k] for k in ("acceptance_by_wiring", "best_wiring", "acceptance", "positions", "projected_speedup")}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
