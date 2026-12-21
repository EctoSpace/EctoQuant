#!/usr/bin/env python3
"""Requantization gate: can the same `.ecqf` format (same runtime, same kernels, no native changes) hold a better or
smaller model? Tested on decoder layers 54-63 only, from the original BF16 weights, scored with the cached layer-53
path of Step 3 (the shipped layers 0-53 stay as they are), paired per window against the shipped file.

Recipes (bits per module; "gptq" = upstream's rotated GPTQ with Hessians from our calibration set, "rtn" = upstream's
rotated round-to-nearest with clip search; both called from HSOS3/src read-only):
  shipped        the layers stored in models/qwen3.8-27b.ecqf (reference)
  bf16           original weights, no quantization (upper bound for these 10 layers)
  repro          upstream recipe re-run here: MLP gptq 4-bit, attention rtn (3-bit, 4-bit for v_proj and layers 62-63)
  attn_gptq      MLP gptq 4-bit, attention gptq at the upstream attention bits
  gu3            MLP gate/up gptq 3-bit, down gptq 4-bit, attention gptq (upstream bits)   -> smaller
  mlp3           all MLP gptq 3-bit, attention gptq (upstream bits)                        -> smallest without 2-bit
  attn4_gu3      attention gptq 4-bit everywhere, MLP gate/up 3-bit, down 4-bit            -> bits moved to attention

Calibration: 64 WikiText-2 *train* sequences + 32 Python standard-library sequences (files disjoint from the Step 3
code-PPL files), 384 tokens each, propagated densely through the original layers (as upstream does).

  python3 -B experiments/requant/requant_gate.py calib          # calibration ids + their layer-53 states (MLX, GPU)
  python3 -B experiments/requant/requant_gate.py quantize       # per layer: Hessians (MLX) and every recipe (torch, CPU)
  python3 -B experiments/requant/requant_gate.py roundtrip      # our rtn on stored attention modules == stored tensors?
  python3 -B experiments/requant/requant_gate.py eval --recipe attn_gptq
  python3 -B experiments/requant/requant_gate.py report
"""

from __future__ import annotations

import argparse
import gc
import importlib
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.dont_write_bytecode = True
sys.path.insert(0, str(ROOT / "experiments/sct_probe"))
sys.path.insert(0, str(ROOT / "experiments/dsl_cartridge"))
sys.path.insert(0, str(ROOT / "HSOS3/src"))
import common as C  # noqa: E402
import reference_runner as rr  # noqa: E402

WORK = HERE / "work"
QDIR = WORK / "q"
RESULTS = HERE / "results"
HF = ROOT / "models/hf_orig"
DSL = ROOT / "experiments/dsl_cartridge"
LAYERS = range(54, 64)
N_LAYERS = 64
GS = 128
ATTN_LEAVES = ("q_proj", "k_proj", "v_proj", "o_proj", "in_proj_qkv", "in_proj_z", "out_proj")
MLP_LEAVES = ("gate_proj", "up_proj", "down_proj")
CALIB_CODE = ("argparse", "inspect", "typing", "functools", "dataclasses", "enum")
RECIPES = ("repro", "attn_gptq", "gu3", "mlp3", "attn4_gu3")


def upstream_attn_bits(leaf: str, layer: int) -> int:
    return 4 if (leaf == "v_proj" or layer == 0 or layer >= N_LAYERS - 2) else 3


def recipe_spec(recipe: str, leaf: str, layer: int) -> tuple[int, str]:
    if leaf in MLP_LEAVES:
        bits = {"repro": 4, "attn_gptq": 4, "gu3": 3 if leaf != "down_proj" else 4, "mlp3": 3,
                "attn4_gu3": 3 if leaf != "down_proj" else 4}[recipe]
        return bits, "gptq"
    bits = 4 if recipe == "attn4_gu3" else upstream_attn_bits(leaf, layer)
    return bits, "rtn" if recipe == "repro" else "gptq"


def mx_():
    import mlx.core as mx
    return mx


# =============================================================================================
# Original BF16 weights (only the shards holding layers 54-63)
# =============================================================================================


class HFLayers:
    def __init__(self) -> None:
        self.index = json.loads((HF / "model.safetensors.index.json").read_text())["weight_map"]

    def layer_state(self, li: int) -> dict[str, np.ndarray]:
        from safetensors import safe_open

        pre = f"model.language_model.layers.{li}."
        keys = [k for k in self.index if k.startswith(pre)]
        out = {}
        for shard in sorted({self.index[k] for k in keys}):
            with safe_open(str(HF / shard), framework="pt") as f:
                for k in keys:
                    if self.index[k] == shard:
                        out["model.layers." + k[len("model.language_model.layers."):]] = f.get_tensor(k).float().numpy()
        return out


class Provider:
    """Weights interface of reference_runner (dense/linear/tc) for one layer: dense tensors from the BF16 state,
    linears from `lin` (name -> callable or float32 [out, in] matrix)."""

    def __init__(self, state: dict, lin: dict, tc: dict) -> None:
        self.state, self.lin, self.tc = state, lin, tc

    def dense(self, name: str):
        return mx_().array(self.state[name].astype(np.float32))

    def linear(self, name: str):
        v = self.lin[name]
        if callable(v):
            return v
        w = mx_().array(v)
        return lambda x: x @ w.T


class Recorder:
    """Pass-through linear that accumulates H = sum x^T x over every call (float32)."""

    def __init__(self, w: np.ndarray) -> None:
        mx = mx_()
        self.w = mx.array(w)
        self.H = mx.zeros((w.shape[1], w.shape[1]), dtype=mx.float32)
        self.n = 0

    def __call__(self, x):
        mx = mx_()
        x2 = x.reshape(-1, x.shape[-1]).astype(mx.float32)
        self.H = self.H + x2.T @ x2
        self.n += x2.shape[0]
        return x @ self.w.T


def one_layer(provider, li: int):
    from partial import PartialModel

    return PartialModel(provider, [li])


def linear_names(state: dict, li: int) -> list[str]:
    p = f"model.layers.{li}."
    return sorted(k[:-len(".weight")] for k in state if k.endswith(".weight") and k.split(".")[-2] in ATTN_LEAVES + MLP_LEAVES)


# =============================================================================================
# calib
# =============================================================================================


def cmd_calib(a) -> int:
    from datasets import load_dataset
    from tokenizers import Tokenizer
    from partial import PartialModel

    mx = mx_()
    tok = Tokenizer.from_file(str(C.TOKDIR / "tokenizer.json"))
    parts, total = [], 0
    for row in load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="train"):
        t = row["text"].strip()
        if len(t) >= 40:
            parts.append(t)
            total += len(t)
        if total > 64 * 384 * 6:
            break
    wiki = tok.encode("\n\n".join(parts), add_special_tokens=False).ids
    code = tok.encode("\n\n".join(Path(importlib.import_module(n).__file__).read_text(encoding="utf-8") for n in CALIB_CODE),
                      add_special_tokens=False).ids
    # wiki rows come from the start of the train split; skip the part Step 3 used for its anchors (first 12 x 128 tokens)
    wiki = wiki[2048:]
    seqs = [wiki[k * 384:(k + 1) * 384] for k in range(64)] + [code[k * 384:(k + 1) * 384] for k in range(32)]
    assert all(len(s) == 384 for s in seqs)
    WORK.mkdir(parents=True, exist_ok=True)
    (WORK / "calib_ids.json").write_text(json.dumps(seqs))
    w = rr.FileWeights(C.MODEL)
    pm = PartialModel(w, range(54))
    out = np.lib.format.open_memmap(WORK / "calib_h53.npy", mode="w+", dtype=np.float32, shape=(len(seqs), 384, 5120))
    t0 = time.time()
    for k, s in enumerate(seqs):
        out[k] = np.array(pm.run_layers(w.embed(s), rr.Cache(pm)).astype(mx.float32))
        if k % 16 == 0:
            print(f"calib {k + 1}/{len(seqs)}, {time.time() - t0:.0f} s", flush=True)
    out.flush()
    return 0


# =============================================================================================
# quantize: per layer, Hessians from dense propagation, then every recipe
# =============================================================================================


def cmd_quantize(a) -> int:
    import torch
    from hsos_v3.shared_dict import QuantMat

    mx = mx_()
    torch.set_num_threads(8)
    hf = HFLayers()
    w = rr.FileWeights(C.MODEL)
    tc = dict(w.tc)
    prog = WORK / "quantize_progress.json"
    done = json.loads(prog.read_text()) if prog.exists() else {"next": LAYERS[0]}
    hid_path = WORK / "calib_hidden.npy"
    hid = np.load(WORK / "calib_h53.npy") if done["next"] == LAYERS[0] else np.load(hid_path)
    QDIR.mkdir(parents=True, exist_ok=True)
    for li in LAYERS:
        if li < done["next"]:
            continue
        t0 = time.time()
        state = hf.layer_state(li)
        names = linear_names(state, li)
        rec = {n: Recorder(state[n + ".weight"]) for n in names}
        pm = one_layer(Provider(state, rec, tc), li)
        new = np.empty_like(hid)
        for k in range(hid.shape[0]):
            h = pm.run_layers(mx.array(hid[k]), rr.Cache(pm))
            new[k] = np.array(h)
            if k % 8 == 7:
                mx.eval(*[r.H for r in rec.values()])
        Hs = {n: np.array(r.H / r.n) for n, r in rec.items()}
        t_h = time.time() - t0
        del pm, rec
        gc.collect()
        mx.clear_cache()
        layer_rec = {}
        for n in names:
            leaf = n.split(".")[-1]
            W = torch.from_numpy(state[n + ".weight"])
            H = torch.from_numpy(Hs[n])
            cache = {}
            for recipe in RECIPES:
                bits, method = recipe_spec(recipe, leaf, li)
                key = (bits, method)
                if key not in cache:
                    t1 = time.time()
                    qm = QuantMat.from_float(W, H if method == "gptq" else None, bits, GS, method=method)
                    cache[key] = {"qweight": qm.qweight.numpy(), "scales": qm.scales.numpy(), "zeros": qm.zeros.numpy(),
                                  "bits": bits, "block": qm.block, "seed": qm.seed, "method": method, "seconds": time.time() - t1}
                    np.savez(QDIR / f"{n}.b{bits}.{method}.npz", **{k: np.asarray(v) for k, v in cache[key].items()})
                layer_rec[f"{n}|{recipe}"] = {"bits": bits, "method": method}
        new_path = WORK / "calib_hidden.tmp.npy"
        np.save(new_path, new)
        new_path.replace(hid_path)
        hid = new
        done["next"] = li + 1
        prog.write_text(json.dumps(done))
        print(f"layer {li}: {len(names)} linears, Hessians {t_h:.0f} s, quantized in {time.time() - t0 - t_h:.0f} s", flush=True)
    return 0


# =============================================================================================
# eval
# =============================================================================================


def deq_dense(npz: Path) -> np.ndarray:
    import torch
    from hsos_v2.butterfly_layer import apply_q_base_inverse
    from hsos_v3.shared_dict import unpack_u32

    z = np.load(npz)
    bits, block, seed = int(z["bits"]), int(z["block"]), int(z["seed"])
    s, zz = torch.from_numpy(z["scales"]).float(), torch.from_numpy(z["zeros"]).float()
    out_f, ng = s.shape
    in_f = ng * GS
    q = unpack_u32(torch.from_numpy(z["qweight"]), bits, in_f).float().reshape(out_f, ng, GS)
    wr = (q * s.unsqueeze(-1) + zz.unsqueeze(-1)).reshape(out_f, in_f)
    return apply_q_base_inverse(wr, block_size=block, seed=seed).numpy()


def module_bytes(out_f: int, in_f: int, bits: int) -> int:
    return out_f * in_f * bits // 8 + 2 * 2 * out_f * (in_f // GS)


def cmd_eval(a) -> int:
    mx = mx_()
    ids = json.loads((DSL / "work/ids.json").read_text())
    keys = [(f"wiki{k:03d}", ids["wiki_all"][k]) for k in ids["wiki_subset_idx"]] + [(f"code{k:02d}", s) for k, s in enumerate(ids["code"])]
    w = rr.FileWeights(C.MODEL)
    tc = dict(w.tc)
    hf = HFLayers() if a.recipe != "shipped" else None
    hid = [mx.array(np.load(DSL / f"work/prefix/{k}.npy")) for k, _ in keys]
    nbytes = 0
    t0 = time.time()
    for li in LAYERS:
        if a.recipe == "shipped":
            from partial import PartialModel

            pm = PartialModel(w, [li])
            for n, d in w.manifest["modules"].items():
                if n.startswith(f"model.layers.{li}.") and d.get("type") == "qlinear":
                    nbytes += module_bytes(d["out"], d["in"], d["bits"])
        else:
            state = hf.layer_state(li)
            lin = {}
            for n in linear_names(state, li):
                if a.recipe == "bf16":
                    lin[n] = state[n + ".weight"]
                    nbytes += state[n + ".weight"].size * 2
                else:
                    bits, method = recipe_spec(a.recipe, n.split(".")[-1], li)
                    lin[n] = deq_dense(QDIR / f"{n}.b{bits}.{method}.npz")
                    nbytes += module_bytes(*lin[n].shape, bits)
            pm = one_layer(Provider(state, lin, tc), li)
        for j in range(len(hid)):
            hid[j] = pm.run_layers(hid[j], rr.Cache(pm))
        mx.eval(*hid)
        del pm
        gc.collect()
        mx.clear_cache()
        print(f"  {a.recipe}: layer {li} done, {time.time() - t0:.0f} s", flush=True)
    norm, head = w.dense("model.norm.weight"), w.linear("lm_head")
    wins = []
    for (k, s), h in zip(keys, hid):
        lg = head(rr.rms1p(h[:-1], norm, w.tc["rms_norm_eps"]))
        tgt = mx.array(s[1:])
        nll = mx.sum(mx.logsumexp(lg, axis=-1) - mx.take_along_axis(lg, tgt[:, None], axis=-1)[:, 0])
        wins.append({"key": k, "nll": float(nll), "n": len(s) - 1})
    res = {"recipe": a.recipe, "linear_bytes_layers_54_63": nbytes, "windows": wins, "seconds": time.time() - t0}
    for grp in ("wiki", "code"):
        ws = [x for x in wins if x["key"].startswith(grp)]
        res[f"{grp}_ppl"] = math.exp(sum(x["nll"] for x in ws) / sum(x["n"] for x in ws))
    RESULTS.mkdir(parents=True, exist_ok=True)
    C.save_json(RESULTS / f"{a.recipe}.json", res)
    print(f"{a.recipe}: wiki PPL {res['wiki_ppl']:.4f}, code PPL {res['code_ppl']:.4f}, linear bytes (L54-63) {nbytes / 2**30:.3f} GiB", flush=True)
    return 0


# =============================================================================================
# roundtrip + report
# =============================================================================================


def cmd_roundtrip(a) -> int:
    """Our rtn run on the BF16 weights of every rtn-quantized (attention) module of layer 54 vs the stored tensors."""
    import torch
    from hsos_v3.shared_dict import QuantMat

    w = rr.FileWeights(C.MODEL)
    state = HFLayers().layer_state(54)
    rows = []
    for n in linear_names(state, 54):
        if n.split(".")[-1] in MLP_LEAVES:
            continue
        d = w.manifest["modules"][n]
        qm = QuantMat.from_float(torch.from_numpy(state[n + ".weight"]), None, d["bits"], GS, method="rtn")
        sq = np.asarray(w.raw(d["qweight"])).view(np.int32)
        ss, sz = w.f32(d["scales"]), w.f32(d["zeros"])
        rows.append({"module": n, "bits": d["bits"], "seed_match": qm.seed == d["rademacher_seed"], "block_match": qm.block == d["block_size"],
                     "qweight_word_match": float(np.mean(qm.qweight.numpy().reshape(-1) == sq.reshape(-1))),
                     "scales_max_abs_diff": float(np.abs(qm.scales.float().numpy() - ss.reshape(qm.scales.shape)).max()),
                     "zeros_max_abs_diff": float(np.abs(qm.zeros.float().numpy() - sz.reshape(qm.zeros.shape)).max())})
        print(rows[-1], flush=True)
    C.save_json(RESULTS / "roundtrip.json", rows)
    return 0


def ratio_ci(base: list[dict], other: list[dict], reps: int = 4000, seed: int = 1234):
    import random

    rng = random.Random(seed)
    d = [(o["nll"] - b["nll"], b["n"]) for b, o in zip(base, other)]
    point = math.exp(math.fsum(x for x, _ in d) / sum(n for _, n in d))
    st = sorted(math.exp(math.fsum(x for x, _ in p) / sum(n for _, n in p)) for p in ([d[rng.randrange(len(d))] for _ in d] for _ in range(reps)))
    return point, st[int(0.025 * reps)], st[int(0.975 * reps) - 1]


def cmd_report(a) -> int:
    base = json.loads((RESULTS / "shipped.json").read_text())
    rows = []
    for r in ("shipped", "bf16", "repro") + RECIPES[1:]:
        f = RESULTS / f"{r}.json"
        if not f.exists():
            continue
        x = json.loads(f.read_text())
        row = {"recipe": r, "gib_54_63": x["linear_bytes_layers_54_63"] / 2**30, "wiki_ppl": x["wiki_ppl"], "code_ppl": x["code_ppl"]}
        for grp in ("wiki", "code"):
            row[f"{grp}_ratio"] = ratio_ci([w for w in base["windows"] if w["key"].startswith(grp)], [w for w in x["windows"] if w["key"].startswith(grp)])
        rows.append(row)
        print(f"| {r} | {row['gib_54_63']:.3f} | {row['wiki_ppl']:.4f} | {(row['wiki_ratio'][0] - 1) * 100:+.2f}% "
              f"[{(row['wiki_ratio'][1] - 1) * 100:+.2f}, {(row['wiki_ratio'][2] - 1) * 100:+.2f}] | {row['code_ppl']:.4f} | "
              f"{(row['code_ratio'][0] - 1) * 100:+.2f}% |")
    C.save_json(RESULTS / "summary.json", rows)
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=("calib", "quantize", "roundtrip", "eval", "report"))
    ap.add_argument("--recipe", default="shipped", choices=("shipped", "bf16") + RECIPES)
    a = ap.parse_args()
    t0 = time.time()
    rc = {"calib": cmd_calib, "quantize": cmd_quantize, "roundtrip": cmd_roundtrip, "eval": cmd_eval, "report": cmd_report}[a.cmd](a)
    print(f"{a.cmd} done in {time.time() - t0:.0f} s")
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
