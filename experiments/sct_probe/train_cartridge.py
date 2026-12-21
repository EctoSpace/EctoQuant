#!/usr/bin/env python3
"""Part 2 (Test A): train a Butterfly Phase Cartridge on the frozen `.ecqf` with MLX and export it as `.ecpl`.

Only the plate angles theta of the MLP gate/up/down projections of layers [L0, 64) are trainable; every base
tensor is read-only (the model is memory-mapped read-only). Loss is next-token cross-entropy on the self-distilled
JSON targets only (prompt positions masked), plus a tiny L2 penalty on theta.

Memory: the frozen prefix (layers 0..L0-1) runs once per example in its own phase and only its output hidden state
is kept; the training phase loads layers L0..63, the final norm and lm_head, nothing else.

  python3 -B experiments/sct_probe/train_cartridge.py --smoke
  python3 -B experiments/sct_probe/train_cartridge.py --l0 54 --epochs 6
"""

from __future__ import annotations

import argparse
import gc
import json
import time

import mlx.core as mx
import mlx.optimizers as optim
import numpy as np
from mlx.utils import tree_map

import common as C
import reference_runner as rr
from partial import PartialModel

SK = C.WORK / "skill"


def peak_gib() -> float:
    f = getattr(mx, "get_peak_memory", None) or mx.metal.get_peak_memory
    return f() / 2**30


def load_examples() -> list[dict]:
    rows = json.loads((SK / "teacher.json").read_text(encoding="utf-8"))
    return [{"i": r["i"], "ids": r["plain_ids"] + r["target_ids"], "P": len(r["plain_ids"])} for r in rows if r["pass"]]


def load_anchors(n_wiki: int = 6, n_py: int = 2, seq: int = 128) -> list[dict]:
    """General-text anchor sequences, disjoint from the WikiText-2 *test* PPL slice: WikiText-2 train split (rows of
    40+ characters joined like the slice) and two Python chunks of this repo (python/wrap_ecqf.py)."""
    from datasets import load_dataset
    from tokenizers import Tokenizer

    tok = Tokenizer.from_file(str(C.TOKDIR / "tokenizer.json"))
    parts, total = [], 0
    for row in load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="train"):
        t = row["text"].strip()
        if len(t) >= 40:
            parts.append(t)
            total += len(t) + 2
        if total >= 8 * n_wiki * seq:
            break
    wiki = tok.encode("\n\n".join(parts), add_special_tokens=False).ids
    py = tok.encode((C.ROOT / "python/wrap_ecqf.py").read_text(encoding="utf-8"), add_special_tokens=False).ids
    seqs = [wiki[k * seq:(k + 1) * seq] for k in range(n_wiki)] + [py[k * seq:(k + 1) * seq] for k in range(n_py)]
    assert all(len(s) == seq for s in seqs)
    return [{"i": f"a{k}", "ids": s, "anchor": True} for k, s in enumerate(seqs)]


def prefix_states(w, exs: list[dict], l0: int, stem: str = "prefix") -> list[np.ndarray]:
    cache_file = SK / f"{stem}_L{l0}.npz"
    if cache_file.exists():
        z = np.load(cache_file)
        if all(f"h{e['i']}" in z for e in exs):
            return [z[f"h{e['i']}"] for e in exs]
    t0 = time.time()
    pm = PartialModel(w, range(l0))
    hs = [np.array(pm.run_layers(w.embed(e["ids"]), rr.Cache(pm))) for e in exs]
    np.savez(cache_file, **{f"h{e['i']}": h for e, h in zip(exs, hs)})
    print(f"prefix layers 0-{l0 - 1}: {len(exs)} examples in {time.time() - t0:.1f} s, MLX peak {peak_gib():.2f} GiB", flush=True)
    del pm
    gc.collect()
    mx.clear_cache()
    return hs


def export(params: dict, w, path, meta: dict) -> tuple[bytes, dict]:
    plates, qparams = [], {}
    for name, p in sorted(params.items()):
        th = np.array(p, dtype=np.float32)
        d = w.manifest["modules"][name]
        mx_abs = float(np.abs(th).max())
        if mx_abs == 0.0:
            continue
        scale = np.float32(mx_abs / 127.0)
        q = np.clip(np.rint(th / scale), -127, 127).astype(np.int8)
        plates.append(C.ef.Plate(name, list(d["phase_strides"]), d["in"] // 2, float(scale), q.tobytes()))
        qparams[name] = mx.array(q.astype(np.float32) * scale)
    blob = C.ef.build_ecpl(plates, w.bm.fingerprint, meta)
    C.ef.read_ecpl(blob)
    path.write_bytes(blob)
    return blob, qparams


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--l0", type=int, default=54, help="first trained layer (MLP plates of layers l0..63)")
    ap.add_argument("--epochs", type=int, default=6)
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--l2", type=float, default=1e-4, help="L2 weight on sum(theta^2) per plate, averaged over plates")
    ap.add_argument("--batch", type=int, default=5)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--smoke", action="store_true", help="time one forward+backward and exit")
    ap.add_argument("--out", default=str(C.CARTRIDGE))
    ap.add_argument("--anchor-kl", type=float, default=0.0,
                    help="weight of KL(base || cartridge) on general-text anchor sequences (0 = pure skill loss)")
    ap.add_argument("--tag", default="", help="suffix for the results file")
    a = ap.parse_args()
    t_all = time.time()
    exs = load_examples()
    print(f"{len(exs)} training examples, lengths {min(len(e['ids']) for e in exs)}-{max(len(e['ids']) for e in exs)} tokens", flush=True)
    w = rr.FileWeights(C.MODEL)
    hs = prefix_states(w, exs, a.l0)
    anchors, ahs = [], []
    if a.anchor_kl > 0:
        anchors = load_anchors()
        ahs = prefix_states(w, anchors, a.l0, stem="prefix_anchor")
    t0 = time.time()
    model = PartialModel(w, range(a.l0, 64), head=True)
    print(f"loaded layers {a.l0}-63 + head in {time.time() - t0:.1f} s, RSS {rr.peak_rss_gib():.2f} GiB", flush=True)
    qls = {}
    for li in range(a.l0, 64):
        for key, m in (("gate", "gate_proj"), ("up", "up_proj"), ("down", "down_proj")):
            qls[f"model.layers.{li}.mlp.{m}"] = model.layers[li][key]
    params = {n: mx.zeros((len(q.strides), q.d["in"] // 2)) for n, q in qls.items()}
    n_angles = sum(p.size for p in params.values())

    def loss_fn(prm, h0, P, tgt):
        for n, q in qls.items():
            q.theta = prm[n]
        h = model.run_layers(h0, rr.Cache(model), eval_each=False)
        logits = model.lm_head(rr.rms1p(h[P - 1:-1], model.norm, model.eps))
        ce = mx.mean(mx.logsumexp(logits, axis=-1) - mx.take_along_axis(logits, tgt[:, None], axis=-1)[:, 0])
        reg = sum(mx.sum(p * p) for p in prm.values()) / len(prm)
        return ce + a.l2 * reg, ce

    vg = mx.value_and_grad(loss_fn)

    def anchor_logp(prm, h0):
        for n, q in qls.items():
            q.theta = prm[n]
        h = model.run_layers(h0, rr.Cache(model), eval_each=False)
        logits = model.lm_head(rr.rms1p(h, model.norm, model.eps))
        return logits - mx.logsumexp(logits, axis=-1, keepdims=True)

    def anchor_loss(prm, h0, base_lp):
        kl = mx.mean(mx.sum(mx.exp(base_lp) * (base_lp - anchor_logp(prm, h0)), axis=-1))
        reg = sum(mx.sum(p * p) for p in prm.values()) / len(prm)
        return a.anchor_kl * kl + a.l2 * reg, kl

    vg_anchor = mx.value_and_grad(anchor_loss)
    base_lps = []
    for h in ahs:
        lp = anchor_logp(params, mx.array(h))
        mx.eval(lp)
        base_lps.append(lp)

    def kl_only(prm) -> float:
        if not anchors:
            return 0.0
        return float(np.mean([float(anchor_loss(prm, mx.array(h), b)[1]) for h, b in zip(ahs, base_lps)]))

    def ce_only(prm) -> float:
        tot = 0.0
        for e, h in zip(exs, hs):
            _, ce = loss_fn(prm, mx.array(h), e["P"], mx.array(e["ids"][e["P"]:]))
            tot += float(ce)
        return tot / len(exs)

    if a.smoke:
        e, h = exs[0], hs[0]
        for k in range(2):
            t1 = time.time()
            (lv, ce), g = vg(params, mx.array(h), e["P"], mx.array(e["ids"][e["P"]:]))
            mx.eval(lv, g)
            print(f"smoke step {k}: {len(e['ids'])} tokens, loss {float(lv):.4f}, {time.time() - t1:.2f} s, MLX peak {peak_gib():.2f} GiB, "
                  f"RSS {rr.peak_rss_gib():.2f} GiB, |grad| max {max(float(mx.abs(x).max()) for x in g.values()):.3e}", flush=True)
        return 0

    opt = optim.Adam(learning_rate=a.lr)
    rng = np.random.default_rng(a.seed)
    base_ce = ce_only(params)
    print(f"{len(params)} plates, {n_angles:,} trainable angles; base CE on targets {base_ce:.4f}", flush=True)
    log = [{"epoch": 0, "ce": base_ce}]
    t_train = time.time()
    base_kl = kl_only(params)
    for ep in range(1, a.epochs + 1):
        order = rng.permutation(len(exs) + len(anchors))
        ep_ce, ep_kl = [], []
        for b0 in range(0, len(order), a.batch):
            acc = None
            idx = order[b0:b0 + a.batch]
            for j in idx:
                if j < len(exs):
                    e, h = exs[j], hs[j]
                    (lv, ce), g = vg(params, mx.array(h), e["P"], mx.array(e["ids"][e["P"]:]))
                    ep_ce.append(float(ce))
                else:
                    (lv, kl), g = vg_anchor(params, mx.array(ahs[j - len(exs)]), base_lps[j - len(exs)])
                    ep_kl.append(float(kl))
                acc = g if acc is None else tree_map(lambda x, y: x + y, acc, g)
                mx.eval(acc)
            acc = tree_map(lambda x: x / len(idx), acc)
            params = opt.apply_gradients(acc, params)
            mx.eval(params)
        mean_abs = float(np.mean([float(mx.abs(p).mean()) for p in params.values()]))
        log.append({"epoch": ep, "ce_running": float(np.mean(ep_ce)), "anchor_kl_running": float(np.mean(ep_kl)) if ep_kl else None,
                    "mean_abs_theta": mean_abs, "max_abs_theta": max(float(mx.abs(p).max()) for p in params.values()),
                    "seconds": time.time() - t_train})
        print(f"epoch {ep}: running CE {np.mean(ep_ce):.4f}" + (f", anchor KL {np.mean(ep_kl):.4f}" if ep_kl else "")
              + f", mean |theta| {mean_abs:.4f}, {time.time() - t_train:.0f} s, MLX peak {peak_gib():.2f} GiB", flush=True)
    train_s = time.time() - t_train
    float_ce = ce_only(params)
    meta = {"name": "sct-skill-test" + (f"-{a.tag}" if a.tag else ""), "skill": "strict 3-key JSON reply {intent, steps, verdict}",
            "trained_plates": f"mlp gate/up/down of layers {a.l0}-63", "examples": len(exs), "epochs": a.epochs, "lr": a.lr,
            "l2": a.l2, "batch": a.batch, "seed": a.seed, "quantization": "int8 per plate, scale = max|theta|/127",
            "anchor_kl": a.anchor_kl, "anchor_sequences": len(anchors)}
    out = C.ROOT / a.out if not str(a.out).startswith("/") else C.Path(a.out)
    blob, qparams = export(params, w, out, meta)
    quant_ce = ce_only(qparams)
    rec = {"l0": a.l0, "plates": len(params), "angles": n_angles, "examples": len(exs), "log": log, "train_seconds": train_s,
           "total_seconds": time.time() - t_all, "ce_base": base_ce, "ce_trained_float": float_ce, "ce_trained_int8": quant_ce,
           "anchor_kl_base": base_kl, "anchor_kl_int8": kl_only(qparams),
           "ecpl": C.rel(out), "ecpl_bytes": len(blob), "mlx_peak_gib": peak_gib(), "peak_rss_gib": rr.peak_rss_gib(), "meta": meta}
    C.save_json(C.HERE / f"results_train{'_' + a.tag if a.tag else ''}.json", rec)
    print(f"anchor KL {base_kl:.4f} -> {rec['anchor_kl_int8']:.4f}; "
          f"CE base {base_ce:.4f} -> trained float {float_ce:.4f} -> exported int8 {quant_ce:.4f}; "
          f"{C.rel(out)} {len(blob):,} bytes ({len(blob) / 1024:.1f} KiB); train {train_s:.0f} s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
