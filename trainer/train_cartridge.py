#!/usr/bin/env python3
"""Train an EctoQuant skill cartridge (.ecpl) from your own examples, on a Mac, with the base model frozen.

A cartridge is a set of Butterfly rotation angles for the MLP projections of the last decoder layers (default 54-63,
276,480 angles, about 330 KiB). The native runner applies it inside the input rotation it already performs, so a
loaded cartridge does not slow decoding, and it binds to the exact base model by fingerprint.

Input: a JSON Lines file, one example per line: {"prompt": "...", "completion": "..."}. The prompt is wrapped in the
model's chat template (thinking off); the completion is the reply the model should learn, followed by end-of-turn.

Steps (all resumable from --work):
  1. tokenize, hold out --heldout of the examples (default 10%, at least 4)
  2. cache the output of the frozen layers below --first-layer for every sequence (one forward pass each)
  3. train the angles with Adam on next-token cross-entropy of the completions, optionally with a KL anchor that keeps
     the model's distribution on general text close to the base model (--anchor-kl, recommended 1.0)
  4. export int8 angles to .ecpl, verify the file, and report held-out exact match before and after

  python3 -B trainer/train_cartridge.py --data my_skill.jsonl --out my_skill.ecpl
  ./native/build/ectoquant run --model models/qwen3.8-27b-v2.ecqf --ecpl my_skill.ecpl --prompt "..."

Needs: MLX, numpy, tokenizers, transformers (chat template), datasets (only for --anchor-kl > 0). Memory: about 12 GB
of unified memory during training with the defaults. One GPU job at a time.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.dont_write_bytecode = True
sys.path.insert(0, str(ROOT / "python"))
import ecqformat as ef  # noqa: E402
import reference_runner as rr  # noqa: E402

MODEL = ROOT / "models/qwen3.8-27b-v2.ecqf"
TOKDIR = ROOT / "sidecars/qwen3.8-27b"
IM_END = 248046
MLP = (("gate_proj", "gate"), ("up_proj", "up"), ("down_proj", "down"))


class Layers(rr.Model):
    """reference_runner.Model restricted to a contiguous block of decoder layers (optionally with the head)."""

    def __init__(self, w, layer_ids, head: bool = False) -> None:  # noqa: D401  (mirrors rr.Model.__init__)
        import mlx.core as mx

        self.w = w
        tc = self.tc = dict(w.tc)
        self.L = tc["num_hidden_layers"]
        self.eps = tc["rms_norm_eps"]
        self.hd = tc["head_dim"]
        self.nh, self.nkv = tc["num_attention_heads"], tc["num_key_value_heads"]
        self.lk, self.lv = tc["linear_num_key_heads"], tc["linear_num_value_heads"]
        self.dk, self.dv = tc["linear_key_head_dim"], tc["linear_value_head_dim"]
        self.conv_dim = 2 * self.lk * self.dk + self.lv * self.dv
        self.rot = int(self.hd * 0.25)
        self.inv_freq = mx.array(1.0 / (1e7 ** (np.arange(0, self.rot, 2, dtype=np.float32) / self.rot)))
        self.ids = list(layer_ids)
        self.layers = {}
        for i in self.ids:
            lt, p = tc["layer_types"][i], f"model.layers.{i}."
            L = {"type": lt, "in_ln": w.dense(p + "input_layernorm.weight"), "post_ln": w.dense(p + "post_attention_layernorm.weight"),
                 "gate": w.linear(p + "mlp.gate_proj"), "up": w.linear(p + "mlp.up_proj"), "down": w.linear(p + "mlp.down_proj")}
            if lt == "linear_attention":
                a = p + "linear_attn."
                L.update(qkv=w.linear(a + "in_proj_qkv"), z=w.linear(a + "in_proj_z"), out=w.linear(a + "out_proj"),
                         wa=w.dense(a + "in_proj_a.weight"), wb=w.dense(a + "in_proj_b.weight"), A=-mx.exp(w.dense(a + "A_log")),
                         dt_bias=w.dense(a + "dt_bias"), conv=w.dense(a + "conv1d.weight").reshape(self.conv_dim, -1),
                         norm=w.dense(a + "norm.weight"))
            else:
                a = p + "self_attn."
                L.update(q=w.linear(a + "q_proj"), k=w.linear(a + "k_proj"), v=w.linear(a + "v_proj"), o=w.linear(a + "o_proj"),
                         q_norm=w.dense(a + "q_norm.weight"), k_norm=w.dense(a + "k_norm.weight"))
            self.layers[i] = L
        if head:
            self.norm = w.dense("model.norm.weight")
            self.lm_head = w.linear("lm_head")

    def run(self, h, eval_each: bool = True):
        import mlx.core as mx

        c = rr.Cache(self)
        for i in self.ids:
            L = self.layers[i]
            xn = rr.rms1p(h, L["in_ln"], self.eps)
            h = h + (self.deltanet(L, xn, i, c) if L["type"] == "linear_attention" else self.attention(L, xn, i, c))
            xn = rr.rms1p(h, L["post_ln"], self.eps)
            h = h + L["down"](rr.silu(L["gate"](xn)) * L["up"](xn))
            if eval_each:
                mx.eval(h)
        return h

    def logits(self, h):
        return self.lm_head(rr.rms1p(h, self.norm, self.eps))


def chat_ids(tok, prompt: str) -> list[int]:
    text = tok.apply_chat_template([{"role": "user", "content": prompt}], tokenize=False, add_generation_prompt=True, enable_thinking=False)
    return tok(text, add_special_tokens=False)["input_ids"]


def anchor_sequences(tok, n: int = 16, seq: int = 128) -> list[list[int]]:
    """General text for the KL anchor: WikiText-2 *train* split (never the test split used for perplexity reports)."""
    from datasets import load_dataset

    parts, total = [], 0
    for row in load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="train"):
        t = row["text"].strip()
        if len(t) >= 40:
            parts.append(t)
            total += len(t)
        if total > 8 * n * seq:
            break
    ids = tok("\n\n".join(parts), add_special_tokens=False)["input_ids"]
    return [ids[k * seq:(k + 1) * seq] for k in range(n)]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--model", type=Path, default=MODEL, help="the .ecqf the cartridge is trained for (it binds to that file)")
    ap.add_argument("--tokenizer-dir", type=Path, default=None, help="tokenizer folder (default: auto-detected from --model)")
    ap.add_argument("--name", default="")
    ap.add_argument("--repo", default="", help="owner/name of the repository the cartridge is for (python/revolver.py "
                    "picks it in a clone of that repository)")
    ap.add_argument("--first-layer", type=int, default=None, help="cartridge covers the MLP plates of layers first..last (default: last 10 layers)")
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--batch", type=int, default=5)
    ap.add_argument("--anchor-kl", type=float, default=1.0, help="0 disables the general-text anchor")
    ap.add_argument("--heldout", type=float, default=0.1)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-steps", type=int, default=0, help="stop after this many optimizer steps (smoke test)")
    ap.add_argument("--work", type=Path, default=None, help="cache folder (default: <out>.work)")
    a = ap.parse_args()

    import mlx.core as mx
    import mlx.optimizers as optim
    from mlx.utils import tree_map
    from transformers import AutoTokenizer

    t_all = time.time()
    work = a.work or a.out.with_suffix(".work")
    work.mkdir(parents=True, exist_ok=True)
    sys.path.insert(0, str(ROOT))
    from ectoquant.models import side_of

    tok_dir = a.tokenizer_dir or (side_of(a.model) if (side_of(a.model) / "tokenizer.json").is_file() else TOKDIR)
    tok = AutoTokenizer.from_pretrained(str(tok_dir), local_files_only=True)
    rows = [json.loads(ln) for ln in a.data.read_text(encoding="utf-8").splitlines() if ln.strip()]
    if len(rows) < 8:
        raise SystemExit("need at least 8 examples")
    rng = np.random.default_rng(a.seed)
    order = rng.permutation(len(rows))
    n_ho = max(4, int(round(a.heldout * len(rows))))
    exs = []
    for j, k in enumerate(order):
        r = rows[k]
        P = chat_ids(tok, r["prompt"])
        tgt = tok(r["completion"], add_special_tokens=False)["input_ids"] + [IM_END]
        exs.append({"key": f"ex{k:05d}", "P": len(P), "ids": P + tgt, "heldout": j < n_ho})
    anchors = anchor_sequences(tok) if a.anchor_kl > 0 else []
    print(f"{len(exs)} examples ({n_ho} held out), {len(anchors)} anchor sequences", flush=True)

    w = rr.FileWeights(a.model)
    if not all("sha256" in t for t in w.manifest.get("tensors", {}).values()):
        raise SystemExit(f"refusing to train on {a.model.name}: base .ecqf lacks per-tensor sha256 hashes "
                         "(re-wrap with python/wrap_ecqf.py first so cartridges bind to weight bytes, not layout alone)")
    num_layers = int(w.tc["num_hidden_layers"])
    L0 = max(0, num_layers - 10) if a.first_layer is None else a.first_layer
    if not (0 <= L0 < num_layers):
        raise SystemExit(f"--first-layer {L0} is out of range for a {num_layers}-layer model")
    data_sig = hashlib.sha256(json.dumps([e["ids"] for e in exs] + anchors).encode()).hexdigest()[:16]
    cache = work / f"prefix_L{L0}_{data_sig}"
    cache.mkdir(exist_ok=True)
    jobs = [(e["key"], e["ids"]) for e in exs] + [(f"anc{k:02d}", s) for k, s in enumerate(anchors)]
    todo = [(k, s) for k, s in jobs if not (cache / f"{k}.npy").exists()]
    if todo:
        t0 = time.time()
        low = Layers(w, range(L0))
        for n, (k, s) in enumerate(todo):
            np.save(cache / f"{k}.npy", np.array(low.run(w.embed(s)).astype(mx.float32)))
            if n % 25 == 0:
                print(f"frozen layers 0-{L0 - 1}: {n + 1}/{len(todo)}, {time.time() - t0:.0f} s", flush=True)
        del low
        mx.clear_cache()
    top = Layers(w, range(L0, w.tc["num_hidden_layers"]), head=True)
    q = {f"model.layers.{i}.mlp.{m}": top.layers[i][key] for i in top.ids for m, key in MLP}
    prm = {n: mx.zeros((len(ql.strides), ql.d["in"] // 2)) for n, ql in q.items()}

    def hidden(p, key):
        for n, ql in q.items():
            ql.theta = None if p is None else p[n]
        return top.run(mx.array(np.load(cache / f"{key}.npy")), eval_each=False)

    def ce(p, e):
        lg = top.logits(hidden(p, e["key"])[e["P"] - 1:-1])
        t = mx.array(e["ids"][e["P"]:])
        return mx.mean(mx.logsumexp(lg, axis=-1) - mx.take_along_axis(lg, t[:, None], axis=-1)[:, 0])

    def logp(p, key):
        lg = top.logits(hidden(p, key))
        return lg - mx.logsumexp(lg, axis=-1, keepdims=True)

    def kl(p, key, base):
        return a.anchor_kl * mx.mean(mx.sum(mx.exp(base) * (base - logp(p, key)), axis=-1))

    def exact(p, e) -> tuple[bool, float]:
        lg = top.logits(hidden(p, e["key"])[e["P"] - 1:-1])
        am = np.array(mx.argmax(lg, axis=-1))
        m = am == np.array(e["ids"][e["P"]:])
        return bool(m.all()), float(m.mean())

    train = [e for e in exs if not e["heldout"]]
    held = [e for e in exs if e["heldout"]]
    before = [exact(None, e) for e in held]
    print(f"held-out teacher-forced exact match before training: {sum(x[0] for x in before)}/{len(held)}", flush=True)
    vg_ce, vg_kl = mx.value_and_grad(ce), mx.value_and_grad(kl)
    opt = optim.Adam(learning_rate=a.lr)
    step, anc_i, t0 = 0, 0, time.time()
    for ep in range(1, a.epochs + 1):
        perm = rng.permutation(len(train))
        losses = []
        for b0 in range(0, len(perm), a.batch):
            idx = perm[b0:b0 + a.batch]
            acc = None
            for j in idx:
                lv, g = vg_ce(prm, train[j])
                g = tree_map(lambda x: x / len(idx), g)
                acc = g if acc is None else tree_map(lambda x, y: x + y, acc, g)
                mx.eval(acc)
                losses.append(float(lv))
            if anchors:
                key = f"anc{anc_i % len(anchors):02d}"
                anc_i += 1
                base = logp(None, key)
                mx.eval(base)
                _, g = vg_kl(prm, key, base)
                acc = tree_map(lambda x, y: x + y, acc, g)
            prm = opt.apply_gradients(acc, prm)
            mx.eval(prm)
            step += 1
            if step % 10 == 0:
                print(f"  epoch {ep} step {step}: loss {np.mean(losses[-50:]):.4f}, {time.time() - t0:.0f} s", flush=True)
            if a.max_steps and step >= a.max_steps:
                break
        if a.max_steps and step >= a.max_steps:
            break
    plates, deq = [], {}
    for n, p in sorted(prm.items()):
        th = np.array(p, dtype=np.float32)
        m = float(np.abs(th).max())
        if m == 0.0:
            continue
        scale = np.float32(m / 127.0)
        qv = np.clip(np.rint(th / scale), -127, 127).astype(np.int8)
        d = w.manifest["modules"][n]
        plates.append(ef.Plate(n, list(d["phase_strides"]), d["in"] // 2, float(scale), qv.tobytes()))
        deq[n] = mx.array(qv.astype(np.float32) * scale)
    meta = {"name": a.name or a.out.stem, "trainer": "trainer/train_cartridge.py", "examples": len(train), "heldout": len(held),
            "first_layer": L0, "lr": a.lr, "epochs": a.epochs, "anchor_kl": a.anchor_kl, "seed": a.seed, "steps": step,
            "data_sha256_16": data_sig}
    if a.repo:
        meta["repo"] = a.repo.lower()
    blob = ef.build_ecpl(plates, w.bm.fingerprint, meta)
    ef.read_ecpl(blob)
    a.out.write_bytes(blob)
    after = [exact(deq, e) for e in held]
    rep = {"out": str(a.out), "bytes": len(blob), "plates": len(plates),
           "held_out_teacher_forced_exact_before": sum(x[0] for x in before),
           "held_out_teacher_forced_exact_after": sum(x[0] for x in after), "held_out": len(held),
           "held_out_token_acc_before": float(np.mean([x[1] for x in before])),
           "held_out_token_acc_after": float(np.mean([x[1] for x in after])),
           "train_seconds": time.time() - t0, "total_seconds": time.time() - t_all, "meta": meta}
    a.out.with_suffix(".report.json").write_text(json.dumps(rep, indent=1), encoding="utf-8")
    print(json.dumps({k: v for k, v in rep.items() if k != "meta"}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
