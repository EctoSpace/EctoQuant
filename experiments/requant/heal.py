#!/usr/bin/env python3
"""Rotation healing: train the existing Butterfly plates of requantized layers 54-63 to undo quantization damage.

Every rotated linear in the .ecqf format carries a 2-stage Givens Butterfly plate that the runtime applies inside the
input rotation it already does (no measurable decode cost; Step 2 of the SCT probe). Here those plates (all linears of
layers 54-63, attention and MLP) are trained on the calibration set so that the requantized layers reproduce the
original BF16 layers' next-token distribution (top-64 distillation, teacher = BF16 layers 54-63 + the shipped head).
The stored quantized weights do not change; the result is the requantized layers plus a plate set (a cartridge that
heals instead of adding a skill). Scored with the same windows and paired CI as requant_gate.py.

Related work: ButterflyQuant (2025) learns butterfly rotations to reduce quantization error layer-wise before
quantizing; BOFT (2023) fine-tunes with butterfly-orthogonal factors. Here the rotations are trained after quantizing,
end-to-end against the BF16 teacher, inside a format whose runtime already applies them.

  python3 -B experiments/requant/heal.py teacher                     # BF16 teacher top-64 on the calibration set
  python3 -B experiments/requant/heal.py train --recipe mlp3 --epochs 2 --lr 1e-3
  python3 -B experiments/requant/heal.py eval --recipe mlp3          # healed recipe on the requant_gate windows
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.dont_write_bytecode = True
sys.path.insert(0, str(HERE))
import requant_gate as G  # noqa: E402
from requant_gate import C, rr  # noqa: E402

TOPK = 64


def mx_():
    import mlx.core as mx
    return mx


def qlinear_from_npz(w, npz: Path, ref: dict):
    """A reference_runner.QLinear over a requantized module (same rotation seed and block as stored, plate theta = 0)."""
    mx = mx_()
    z = np.load(npz)
    d = dict(ref)
    d.update(bits=int(z["bits"]), group_size=G.GS, block_size=int(z["block"]), rademacher_seed=int(z["seed"]))
    if d["block_size"] != ref["block_size"] or d["rademacher_seed"] != ref["rademacher_seed"]:
        raise RuntimeError(f"rotation differs from the stored module ({npz.name}); its signs may not be in the file")
    return rr.QLinear(d, mx.array(z["qweight"].view(np.uint32)), mx.array(z["scales"].astype(np.float32)),
                      mx.array(z["zeros"].astype(np.float32)), mx.array(w.signs(d["in"], d["rademacher_seed"])), None)


def build_layer(w, hf, li: int, recipe: str):
    """PartialModel for layer li whose rotated linears are QLinear objects of `recipe` (or the shipped file)."""
    from partial import PartialModel

    tc = dict(w.tc)
    state = hf.layer_state(li)
    lin = {}
    for n in G.linear_names(state, li):
        if recipe == "shipped":
            lin[n] = w.linear(n)
        else:
            bits, method = G.recipe_spec(recipe, n.split(".")[-1], li)
            lin[n] = qlinear_from_npz(w, G.QDIR / f"{n}.b{bits}.{method}.npz", w.manifest["modules"][n])
    for n in lin:  # the BF16 linear weights are not needed once the quantized modules exist (saves ~1.6 GB per layer)
        state.pop(n + ".weight", None)
    pm = PartialModel(G.Provider(state, lin, tc), [li])
    return pm, {n: q for n, q in lin.items() if isinstance(q, rr.QLinear)}


def cmd_teacher(a) -> int:
    mx = mx_()
    w = rr.FileWeights(C.MODEL)
    hf = G.HFLayers()
    hid = np.load(G.WORK / "calib_h53.npy")
    H = [mx.array(hid[k]) for k in range(hid.shape[0])]
    t0 = time.time()
    for li in G.LAYERS:
        state = hf.layer_state(li)
        pm = G.one_layer(G.Provider(state, {n: state[n + ".weight"] for n in G.linear_names(state, li)}, dict(w.tc)), li)
        for k in range(len(H)):
            H[k] = pm.run_layers(H[k], rr.Cache(pm))
        mx.eval(*H)
        del pm, state
        gc.collect()
        mx.clear_cache()
        print(f"teacher layer {li}, {time.time() - t0:.0f} s", flush=True)
    norm, head = w.dense("model.norm.weight"), w.linear("lm_head")
    idx = np.zeros((len(H), H[0].shape[0], TOPK), dtype=np.int32)
    lp = np.zeros((len(H), H[0].shape[0], TOPK), dtype=np.float32)
    for k, h in enumerate(H):
        lg = head(rr.rms1p(h, norm, w.tc["rms_norm_eps"]))
        lg = lg - mx.logsumexp(lg, axis=-1, keepdims=True)
        top = mx.argpartition(-lg, TOPK, axis=-1)[:, :TOPK]
        idx[k] = np.array(top)
        lp[k] = np.array(mx.take_along_axis(lg, top, axis=-1))
    np.savez(G.WORK / "teacher_top64.npz", idx=idx, lp=lp)
    print(f"teacher top-{TOPK} saved; mean top-{TOPK} mass {float(np.exp(lp).sum(-1).mean()):.4f}")
    return 0


def cmd_train(a) -> int:
    import mlx.optimizers as optim
    from mlx.utils import tree_map

    mx = mx_()
    w = rr.FileWeights(C.MODEL)
    hf = G.HFLayers()
    layers, plates = {}, {}
    for li in G.LAYERS:
        pm, ql = build_layer(w, hf, li, a.recipe)
        layers[li] = pm
        plates.update(ql)
    norm, head = w.dense("model.norm.weight"), w.linear("lm_head")
    eps = w.tc["rms_norm_eps"]
    prm = {n: mx.zeros((len(q.strides), q.d["in"] // 2)) for n, q in plates.items()}
    n_angles = sum(int(p.size) for p in prm.values())
    T = np.load(G.WORK / "teacher_top64.npz")
    tidx, tlp = T["idx"], T["lp"]
    hid = np.load(G.WORK / "calib_h53.npy")
    n_fit = hid.shape[0] - 8  # last 8 calibration sequences are held out for the healing loss curve

    def forward(p, h0):
        for n, q in plates.items():
            q.theta = p[n]
        h = h0
        for li in G.LAYERS:
            h = layers[li].run_layers(h, rr.Cache(layers[li]), eval_each=False)
        lg = head(rr.rms1p(h, norm, eps))
        return lg - mx.logsumexp(lg, axis=-1, keepdims=True)

    def loss(p, h0, ti, tl):
        lps = mx.take_along_axis(forward(p, h0), ti, axis=-1)
        pt = mx.exp(tl)
        pt = pt / mx.sum(pt, axis=-1, keepdims=True)
        return mx.mean(mx.sum(pt * (mx.log(pt) - lps), axis=-1))

    vg = mx.value_and_grad(loss)

    def held() -> float:
        return float(np.mean([float(loss(prm, mx.array(hid[k]), mx.array(tidx[k]), mx.array(tlp[k]))) for k in range(n_fit, hid.shape[0])]))

    opt = optim.Adam(learning_rate=a.lr)
    rng = np.random.default_rng(0)
    log = [{"epoch": 0, "held_kl": held()}]
    print(f"{a.recipe}: {len(plates)} plates, {n_angles:,} angles; held-out top-{TOPK} KL before healing {log[0]['held_kl']:.4f}", flush=True)
    t0 = time.time()
    for ep in range(1, a.epochs + 1):
        run = []
        order = rng.permutation(n_fit)
        for b0 in range(0, n_fit, a.batch):
            acc = None
            for k in order[b0:b0 + a.batch]:
                lv, g = vg(prm, mx.array(hid[k]), mx.array(tidx[k]), mx.array(tlp[k]))
                acc = g if acc is None else tree_map(lambda x, y: x + y, acc, g)
                mx.eval(acc)
                run.append(float(lv))
            prm = opt.apply_gradients(tree_map(lambda x: x / a.batch, acc), prm)
            mx.eval(prm)
        log.append({"epoch": ep, "train_kl": float(np.mean(run)), "held_kl": held(), "seconds": time.time() - t0})
        print(f"epoch {ep}: train KL {log[-1]['train_kl']:.4f}, held-out KL {log[-1]['held_kl']:.4f}, {time.time() - t0:.0f} s", flush=True)
    store = {}
    for n, p in prm.items():
        th = np.array(p, dtype=np.float32)
        m = float(np.abs(th).max())
        sc = np.float32(m / 127.0) if m > 0 else np.float32(1.0)
        store[n + "::q"] = np.clip(np.rint(th / sc), -127, 127).astype(np.int8)
        store[n + "::scale"] = np.array([sc], dtype=np.float32)
    np.savez(G.WORK / f"heal_{a.recipe}.npz", **store)
    C.save_json(G.RESULTS / f"heal_{a.recipe}_train.json", {"recipe": a.recipe, "angles": n_angles, "int8_bytes": n_angles + 4 * len(prm),
                                                            "lr": a.lr, "epochs": a.epochs, "log": log})
    return 0


def cmd_eval(a) -> int:
    mx = mx_()
    ids = json.loads((G.DSL / "work/ids.json").read_text())
    keys = [(f"wiki{k:03d}", ids["wiki_all"][k]) for k in ids["wiki_subset_idx"]] + [(f"code{k:02d}", s) for k, s in enumerate(ids["code"])]
    w = rr.FileWeights(C.MODEL)
    hf = G.HFLayers()
    z = np.load(G.WORK / f"heal_{a.recipe}.npz")
    hid = [mx.array(np.load(G.DSL / f"work/prefix/{k}.npy")) for k, _ in keys]
    for li in G.LAYERS:
        pm, ql = build_layer(w, hf, li, a.recipe)
        for n, q in ql.items():
            q.theta = mx.array(z[n + "::q"].astype(np.float32) * z[n + "::scale"][0])
        for j in range(len(hid)):
            hid[j] = pm.run_layers(hid[j], rr.Cache(pm))
        mx.eval(*hid)
        del pm
        gc.collect()
        mx.clear_cache()
    norm, head = w.dense("model.norm.weight"), w.linear("lm_head")
    wins = []
    for (k, s), h in zip(keys, hid):
        lg = head(rr.rms1p(h[:-1], norm, w.tc["rms_norm_eps"]))
        nll = mx.sum(mx.logsumexp(lg, axis=-1) - mx.take_along_axis(lg, mx.array(s[1:])[:, None], axis=-1)[:, 0])
        wins.append({"key": k, "nll": float(nll), "n": len(s) - 1})
    res = {"recipe": f"{a.recipe}+heal", "windows": wins}
    for grp in ("wiki", "code"):
        ws = [x for x in wins if x["key"].startswith(grp)]
        res[f"{grp}_ppl"] = math.exp(sum(x["nll"] for x in ws) / sum(x["n"] for x in ws))
    C.save_json(G.RESULTS / f"{a.recipe}+heal.json", res)
    print(f"{a.recipe}+heal: wiki PPL {res['wiki_ppl']:.4f}, code PPL {res['code_ppl']:.4f}")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=("teacher", "train", "eval"))
    ap.add_argument("--recipe", default="mlp3")
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--batch", type=int, default=4)
    a = ap.parse_args()
    t0 = time.time()
    rc = {"teacher": cmd_teacher, "train": cmd_train, "eval": cmd_eval}[a.cmd](a)
    print(f"{a.cmd} done in {time.time() - t0:.0f} s")
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
