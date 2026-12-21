#!/usr/bin/env python3
"""Step 3: Butterfly cartridge vs LoRA on the invented Toyl translation skill, same data, same runner, same scoring.

Arms (all adapt only MLP gate/up/down projections; every base tensor stays frozen and read-only):
  bfly   Butterfly phase-plate angles, MLP of layers 54-63 (the .ecpl cartridge format)     276,480 params
  lora1  LoRA rank 1, MLP of layers 60-63 (12 modules; the byte-matched LoRA)              270,336 params
  lora4  LoRA rank 4, MLP of layers 54-63 (30 modules; a conventional, ~10x larger LoRA) 2,703,360 params
  base   no adapter (evaluation only)

Every arm is exported to int8 (one symmetric scale per tensor) and evaluated in that form. Layers 0-53 are never
adapted, so their output is computed once per sequence and cached (`prefix`); training and evaluation run layers 54-63,
the final norm and lm_head on top of the cache in MLX (the reference runner math, which the native runner matches).

Skill score is teacher-forced greedy exact match: the reference Toyl ids are fed, and an example counts only if the
argmax at every target position (including the final end-of-turn token) is the reference token. That is exactly the
condition under which greedy decoding emits the reference text token by token (so it is a slightly strict version of
"greedy output equals the reference string"). The native runner check (`native_eval.py`) decodes for real.

Forgetting: perplexity on WikiText-2 test windows (the 512-token windows of the full-split protocol) and on Python
standard-library source, paired per window against the base model.

  python3 -B experiments/dsl_cartridge/dsl_adapter.py ids
  python3 -B experiments/dsl_cartridge/dsl_adapter.py prefix [--wiki subset|full]
  python3 -B experiments/dsl_cartridge/dsl_adapter.py check-prefix
  python3 -B experiments/dsl_cartridge/dsl_adapter.py train --arm bfly --lr 3e-3 --kl 0 --seed 0 --epochs 3 --tag bfly_lr3e-3
  python3 -B experiments/dsl_cartridge/dsl_adapter.py eval --tag base --arm base
  python3 -B experiments/dsl_cartridge/dsl_adapter.py ppl-full --tag bfly_x
"""

from __future__ import annotations

import argparse
import gc
import hashlib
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
import common as C  # noqa: E402
import reference_runner as rr  # noqa: E402

WORK = HERE / "work"
PREFIX = WORK / "prefix"
ADAPT = WORK / "adapters"
RESULTS = HERE / "results"
FULL_IDS = ROOT / "reports/fair_baselines/ppl_work/full_ids.txt"
L0 = 54
IM_END = 248046
WIN = 512
N_WIKI_SUBSET = 64
CODE_FILES = ("textwrap", "difflib", "fractions", "string")
N_CODE = 24
MODS = ("gate_proj", "up_proj", "down_proj")
KEY = {"gate_proj": "gate", "up_proj": "up", "down_proj": "down"}
ARMS = {"bfly": ("bfly", 0, range(54, 64), MODS), "lora1": ("lora", 1, range(60, 64), MODS), "lora4": ("lora", 4, range(54, 64), MODS),
        "lora1d": ("lora", 1, range(54, 64), ("down_proj",)),
        "base": ("none", 0, range(0), ())}


def mx_():
    import mlx.core as mx
    return mx


def save(path: Path, obj) -> None:
    C.save_json(path, obj)


def load_ids() -> dict:
    return json.loads((WORK / "ids.json").read_text(encoding="utf-8"))


# =============================================================================================
# ids: chat-template prompt ids + reference target ids for every program, anchor and PPL windows
# =============================================================================================


def cmd_ids(a) -> int:
    from tokenizers import Tokenizer
    from transformers import AutoTokenizer
    import importlib

    data = json.loads((WORK / "data.json").read_text(encoding="utf-8"))
    hf = AutoTokenizer.from_pretrained(str(C.TOKDIR), local_files_only=True)
    tok = Tokenizer.from_file(str(C.TOKDIR / "tokenizer.json"))

    def chat(p: str) -> list[int]:
        text = hf.apply_chat_template([{"role": "user", "content": p}], tokenize=False, add_generation_prompt=True, enable_thinking=False)
        return hf(text, add_special_tokens=False)["input_ids"]

    out = {"examples": {}, "wiki": [], "code": [], "anchors": []}
    for split, rows in data.items():
        for r in rows:
            P = chat(r["prompt"])
            tgt = tok.encode(r["toyl"], add_special_tokens=False).ids + [IM_END]
            assert tok.decode(tgt[:-1]) == r["toyl"]
            out["examples"][r["id"]] = {"split": split, "P": len(P), "ids": P + tgt}
    full = [int(t) for t in FULL_IDS.read_text().split()]
    nwin = math.ceil(len(full) / WIN)
    out["wiki_all"] = [full[k * WIN:(k + 1) * WIN] for k in range(nwin)]
    out["wiki_subset_idx"] = [int(round(x)) for x in np.linspace(0, nwin - 1, N_WIKI_SUBSET)]
    srcs, shas = [], {}
    for name in CODE_FILES:
        p = Path(importlib.import_module(name).__file__)
        t = p.read_text(encoding="utf-8")
        srcs.append(t)
        shas[f"{name}.py"] = hashlib.sha256(t.encode()).hexdigest()
    code = tok.encode("\n\n".join(srcs), add_special_tokens=False).ids
    out["code"] = [code[k * WIN:(k + 1) * WIN] for k in range(N_CODE)]
    out["code_files"] = {"python": sys.version.split()[0], "sha256": shas}
    sys.path.insert(0, str(ROOT / "experiments/sct_probe"))
    from train_cartridge import load_anchors  # WikiText-2 *train* split + python/wrap_ecqf.py (disjoint from all evals)
    out["anchors"] = [e["ids"] for e in load_anchors(n_wiki=12, n_py=4, seq=128)]
    (WORK / "ids.json").write_text(json.dumps(out), encoding="utf-8")
    lens = {s: [len(v["ids"]) for v in out["examples"].values() if v["split"] == s] for s in data}
    print({s: (min(v), int(np.mean(v)), max(v), sum(v)) for s, v in lens.items()})
    print(f"wiki windows {nwin}, subset {len(out['wiki_subset_idx'])}, code windows {len(out['code'])}, anchors {len(out['anchors'])}")
    return 0


# =============================================================================================
# prefix: layer-53 output of every sequence (layers 0-53 are identical for every arm)
# =============================================================================================


def prefix_jobs(ids: dict, wiki: str) -> list[tuple[str, list[int]]]:
    jobs = [(k, v["ids"]) for k, v in ids["examples"].items()]
    jobs += [(f"anc{k:02d}", s) for k, s in enumerate(ids["anchors"])]
    jobs += [(f"code{k:02d}", s) for k, s in enumerate(ids["code"])]
    widx = range(len(ids["wiki_all"])) if wiki == "full" else ids["wiki_subset_idx"]
    jobs += [(f"wiki{k:03d}", ids["wiki_all"][k]) for k in widx]
    return jobs


def cmd_prefix(a) -> int:
    from partial import PartialModel

    mx = mx_()
    ids = load_ids()
    PREFIX.mkdir(parents=True, exist_ok=True)
    todo = [(k, s) for k, s in prefix_jobs(ids, a.wiki) if not (PREFIX / f"{k}.npy").exists()]
    print(f"{len(todo)} sequences to compute", flush=True)
    if not todo:
        return 0
    w = rr.FileWeights(C.MODEL)
    t0 = time.time()
    pm = PartialModel(w, range(L0))
    print(f"loaded layers 0-{L0 - 1} in {time.time() - t0:.0f} s", flush=True)
    t0 = time.time()
    for n, (k, s) in enumerate(todo):
        h = pm.run_layers(w.embed(s), rr.Cache(pm))
        np.save(PREFIX / f"{k}.npy", np.array(h.astype(mx.float32)))
        if n % 20 == 0 or n == len(todo) - 1:
            el = time.time() - t0
            print(f"{n + 1}/{len(todo)} {k} ({len(s)} tok), {el:.0f} s, eta {el / (n + 1) * (len(todo) - n - 1):.0f} s", flush=True)
    return 0


# =============================================================================================
# Adapter model (layers 54-63 + head on cached prefix states)
# =============================================================================================


class LoRA:
    """y = base(x) + (x A^T) B^T on the effective (unrotated) input of a frozen QLinear."""

    def __init__(self, base) -> None:
        self.base, self.A, self.B = base, None, None

    def __call__(self, x):
        y = self.base(x)
        return y if self.A is None else y + (x @ self.A.T) @ self.B.T


class Top:
    def __init__(self, arm: str) -> None:
        from partial import PartialModel

        self.mx = mx_()
        self.kind, self.rank, self.layers, self.mods = ARMS[arm]
        self.w = rr.FileWeights(C.MODEL)
        t0 = time.time()
        self.model = PartialModel(self.w, range(L0, 64), head=True)
        self.q, self.lora = {}, {}
        for li in range(L0, 64):
            for m in MODS:
                name = f"model.layers.{li}.mlp.{m}"
                self.q[name] = self.model.layers[li][KEY[m]]
                if self.kind == "lora" and li in self.layers and m in self.mods:
                    self.lora[name] = self.model.layers[li][KEY[m]] = LoRA(self.q[name])
        print(f"{arm}: loaded layers {L0}-63 + head in {time.time() - t0:.0f} s", flush=True)

    def init_params(self, seed: int) -> dict:
        mx = self.mx
        rng = np.random.default_rng(seed)
        prm = {}
        for li in self.layers:
            for m in self.mods:
                name = f"model.layers.{li}.mlp.{m}"
                d = self.q[name].d
                if self.kind == "bfly":
                    prm[name] = mx.zeros((len(d["phase_strides"]), d["in"] // 2))
                else:
                    prm[name + ".A"] = mx.array(rng.standard_normal((self.rank, d["in"])).astype(np.float32) / np.sqrt(d["in"]))
                    prm[name + ".B"] = mx.zeros((d["out"], self.rank))
        return prm

    def install(self, prm: dict | None) -> None:
        if self.kind == "bfly":
            for name in self.q:
                if name in (prm or {}):
                    self.q[name].theta = prm[name]
                elif self.q[name].theta is not None:
                    self.q[name].theta = None
        elif self.kind == "lora":
            for name, lo in self.lora.items():
                lo.A, lo.B = (prm[name + ".A"], prm[name + ".B"]) if prm else (None, None)

    def hidden(self, prm, h0):
        self.install(prm)
        return self.model.run_layers(h0, rr.Cache(self.model), eval_each=False)

    def logits(self, h):
        return self.model.lm_head(rr.rms1p(h, self.model.norm, self.model.eps))


def load_prefix(key: str):
    return mx_().array(np.load(PREFIX / f"{key}.npy"))


def quantize(prm: dict) -> tuple[dict, dict, int]:
    """int8, one symmetric scale per tensor. Returns (dequantized params, int8 arrays + scales, stored bytes)."""
    mx = mx_()
    deq, store, nbytes = {}, {}, 0
    for k, p in prm.items():
        a = np.array(p, dtype=np.float32)
        m = float(np.abs(a).max())
        scale = np.float32(m / 127.0) if m > 0 else np.float32(1.0)
        q = np.clip(np.rint(a / scale), -127, 127).astype(np.int8)
        deq[k] = mx.array(q.astype(np.float32) * scale)
        store[k + "::q"], store[k + "::scale"] = q, np.array([scale], dtype=np.float32)
        nbytes += q.size + 4
    return deq, store, nbytes


def export_ecpl(top: Top, store: dict, path: Path, meta: dict) -> int:
    plates = []
    for k in sorted(x[:-3] for x in store if x.endswith("::q")):
        q, scale = store[k + "::q"], float(store[k + "::scale"][0])
        if not np.any(q):
            continue
        d = top.w.manifest["modules"][k]
        plates.append(C.ef.Plate(k, list(d["phase_strides"]), d["in"] // 2, scale, q.tobytes()))
    blob = C.ef.build_ecpl(plates, top.w.bm.fingerprint, meta)
    C.ef.read_ecpl(blob)
    path.write_bytes(blob)
    return len(blob)


# =============================================================================================
# Evaluation
# =============================================================================================


def eval_examples(top: Top, prm, ids: dict, splits: tuple[str, ...]) -> dict:
    mx = top.mx
    out = {}
    for split in splits:
        rows = []
        for k, v in ids["examples"].items():
            if v["split"] != split:
                continue
            P, seq = v["P"], v["ids"]
            h = top.hidden(prm, load_prefix(k))
            lg = top.logits(h[P - 1:-1])
            tgt = mx.array(seq[P:])
            lse = mx.logsumexp(lg, axis=-1)
            nll = lse - mx.take_along_axis(lg, tgt[:, None], axis=-1)[:, 0]
            am = mx.argmax(lg, axis=-1)
            mx.eval(nll, am)
            am = np.array(am)
            match = am == np.array(seq[P:])
            first_bad = int(np.argmin(match)) if not match.all() else -1
            rows.append({"id": k, "exact": bool(match.all()), "tok_acc": float(match.mean()), "nll": float(np.array(nll).sum()),
                         "n": len(seq) - P, "first_mismatch": first_bad})
        out[split] = {"exact": sum(r["exact"] for r in rows), "n": len(rows), "exact_rate": sum(r["exact"] for r in rows) / len(rows),
                      "tok_acc": float(np.mean([r["tok_acc"] for r in rows])),
                      "nll_per_tok": sum(r["nll"] for r in rows) / sum(r["n"] for r in rows), "rows": rows}
        print(f"  {split}: exact {out[split]['exact']}/{len(rows)}, token acc {out[split]['tok_acc']:.4f}, "
              f"target NLL/tok {out[split]['nll_per_tok']:.4f}", flush=True)
    return out


def window_nll(top: Top, prm, key: str, seq: list[int]) -> tuple[float, int]:
    mx = top.mx
    h = top.hidden(prm, load_prefix(key))
    lg = top.logits(h[:-1])
    tgt = mx.array(seq[1:])
    nll = mx.sum(mx.logsumexp(lg, axis=-1) - mx.take_along_axis(lg, tgt[:, None], axis=-1)[:, 0])
    mx.eval(nll)
    return float(nll), len(seq) - 1


def eval_ppl(top: Top, prm, ids: dict, which: str) -> dict:
    if which == "code":
        keys = [(f"code{k:02d}", s) for k, s in enumerate(ids["code"])]
    else:
        idx = range(len(ids["wiki_all"])) if which == "wiki_full" else ids["wiki_subset_idx"]
        keys = [(f"wiki{k:03d}", ids["wiki_all"][k]) for k in idx]
    wins = []
    t0 = time.time()
    for k, s in keys:
        nll, n = window_nll(top, prm, k, s)
        wins.append({"key": k, "nll": nll, "n": n})
    tot, n = sum(x["nll"] for x in wins), sum(x["n"] for x in wins)
    print(f"  {which}: PPL {math.exp(tot / n):.4f} over {len(wins)} windows ({n} predictions), {time.time() - t0:.0f} s", flush=True)
    return {"ppl": math.exp(tot / n), "n_pred": n, "windows": wins}


def full_eval(top: Top, prm, ids: dict, wiki: str = "wiki_subset") -> dict:
    return {"skill": eval_examples(top, prm, ids, ("dev", "test", "ood")), wiki: eval_ppl(top, prm, ids, wiki),
            "code": eval_ppl(top, prm, ids, "code")}


# =============================================================================================
# Training
# =============================================================================================


def cmd_train(a) -> int:
    import mlx.optimizers as optim
    from mlx.utils import tree_map

    mx = mx_()
    ids = load_ids()
    top = Top(a.arm)
    prm = top.init_params(a.seed)
    n_params = sum(int(p.size) for p in prm.values())
    train = [(k, v) for k, v in ids["examples"].items() if v["split"] == "train"]
    anchors = [f"anc{k:02d}" for k in range(len(ids["anchors"]))]

    def skill_loss(p, h0, P, tgt):
        h = top.hidden(p, h0)
        lg = top.logits(h[P - 1:-1])
        return mx.mean(mx.logsumexp(lg, axis=-1) - mx.take_along_axis(lg, tgt[:, None], axis=-1)[:, 0])

    def logp(p, h0):
        lg = top.logits(top.hidden(p, h0))
        return lg - mx.logsumexp(lg, axis=-1, keepdims=True)

    def kl_loss(p, h0, base_lp):
        return a.kl * mx.mean(mx.sum(mx.exp(base_lp) * (base_lp - logp(p, h0)), axis=-1))

    vg_skill, vg_kl = mx.value_and_grad(skill_loss), mx.value_and_grad(kl_loss)
    opt = optim.Adam(learning_rate=a.lr)
    rng = np.random.default_rng(a.seed)
    log, t0, step, anc_i = [], time.time(), 0, 0
    steps_total = a.epochs * math.ceil(len(train) / a.batch)
    print(f"{a.arm}: {n_params:,} params, {len(train)} train examples, {steps_total} steps, lr {a.lr}, kl {a.kl}, seed {a.seed}", flush=True)
    for ep in range(1, a.epochs + 1):
        order = rng.permutation(len(train))
        ce_run, kl_run = [], []
        for b0 in range(0, len(order), a.batch):
            idx = order[b0:b0 + a.batch]
            acc = None
            for j in idx:
                k, v = train[j]
                ce, g = vg_skill(prm, load_prefix(k), v["P"], mx.array(v["ids"][v["P"]:]))
                g = tree_map(lambda x: x / len(idx), g)
                acc = g if acc is None else tree_map(lambda x, y: x + y, acc, g)
                mx.eval(acc)
                ce_run.append(float(ce))
            if a.kl > 0:
                h0 = load_prefix(anchors[anc_i % len(anchors)])
                anc_i += 1
                base_lp = logp(None, h0)
                mx.eval(base_lp)
                kl, g = vg_kl(prm, h0, base_lp)
                acc = tree_map(lambda x, y: x + y, acc, g)
                mx.eval(acc)
                kl_run.append(float(kl) / a.kl)
            prm = opt.apply_gradients(acc, prm)
            mx.eval(prm)
            step += 1
            if a.max_steps and step >= a.max_steps:
                print(f"  stopping after {step} steps (smoke), {time.time() - t0:.0f} s", flush=True)
                break
            if step % 10 == 0:
                print(f"  step {step}/{steps_total}: CE {np.mean(ce_run[-50:]):.4f}" + (f", anchor KL {np.mean(kl_run[-10:]):.4f}" if kl_run else "")
                      + f", {time.time() - t0:.0f} s", flush=True)
        log.append({"epoch": ep, "ce": float(np.mean(ce_run)), "anchor_kl": float(np.mean(kl_run)) if kl_run else None, "seconds": time.time() - t0})
        print(f"epoch {ep}: CE {log[-1]['ce']:.4f}" + (f", anchor KL {log[-1]['anchor_kl']:.4f}" if kl_run else ""), flush=True)
        if a.max_steps and step >= a.max_steps:
            break
    train_s = time.time() - t0
    deq, store, nbytes = quantize(prm)
    ADAPT.mkdir(parents=True, exist_ok=True)
    np.savez(ADAPT / f"{a.tag}.npz", **store)
    meta = {"arm": a.arm, "lr": a.lr, "kl": a.kl, "seed": a.seed, "epochs": a.epochs, "batch": a.batch, "params": n_params,
            "int8_bytes": nbytes, "train_examples": len(train), "anchors": len(anchors) if a.kl > 0 else 0}
    if top.kind == "bfly":
        meta["ecpl_bytes"] = export_ecpl(top, store, ADAPT / f"{a.tag}.ecpl", {"name": f"toyl-{a.tag}", "skill": "Python to Toyl translation", **meta})
    print(f"exported {a.tag}: {nbytes:,} int8 bytes" + (f", .ecpl {meta['ecpl_bytes']:,} bytes" if "ecpl_bytes" in meta else ""), flush=True)
    rec = {"tag": a.tag, "meta": meta, "train_seconds": train_s, "log": log}
    if a.dev_only:
        rec["skill"] = eval_examples(top, deq, ids, ("dev",))
    else:
        rec.update(full_eval(top, deq, ids))
    rec["mlx_peak_gib"] = (getattr(mx, "get_peak_memory", None) or mx.metal.get_peak_memory)() / 2**30
    RESULTS.mkdir(parents=True, exist_ok=True)
    save(RESULTS / f"{a.tag}.json", rec)
    return 0


def load_adapter(tag: str) -> dict:
    mx = mx_()
    z = np.load(ADAPT / f"{tag}.npz")
    keys = sorted({k.rsplit("::", 1)[0] for k in z.files})
    return {k: mx.array(z[k + "::q"].astype(np.float32) * z[k + "::scale"][0]) for k in keys}


def cmd_eval(a) -> int:
    ids = load_ids()
    top = Top(a.arm)
    prm = None if a.arm == "base" else load_adapter(a.tag)
    rec = {"tag": a.tag, "meta": {"arm": a.arm}, **full_eval(top, prm, ids)}
    if a.arm != "base":
        old = json.loads((RESULTS / f"{a.tag}.json").read_text())
        old.update({k: rec[k] for k in ("skill", "wiki_subset", "code")})
        rec = old
    save(RESULTS / f"{a.tag}.json", rec)
    return 0


def cmd_ppl_full(a) -> int:
    ids = load_ids()
    top = Top(a.arm)
    prm = None if a.arm == "base" else load_adapter(a.tag)
    rec = eval_ppl(top, prm, ids, "wiki_full")
    save(RESULTS / f"{a.tag}__wiki_full.json", rec)
    return 0


def cmd_check_prefix(a) -> int:
    """The cached path with no adapter must reproduce the native runner's per-window NLL on the full-split protocol."""
    ids = load_ids()
    top = Top("base")
    nat = {}
    for ln in (ROOT / "reports/fair_baselines/ppl_work/ectoquant_native__full.progress.jsonl").read_text().splitlines():
        r = json.loads(ln)
        nat[r["begin"] // WIN] = r
    rows = []
    for k in ids["wiki_subset_idx"][:a.n]:
        nll, n = window_nll(top, None, f"wiki{k:03d}", ids["wiki_all"][k])
        ref = nat[k]["nll_sum"]
        assert n == nat[k]["n_pred"]
        rows.append({"window": k, "mlx_nll": nll, "native_nll": ref, "n": n})
        print(f"  window {k}: MLX cached {nll:.3f}, native {ref:.3f}, rel diff {(nll - ref) / ref:+.2e}", flush=True)
    save(RESULTS / "check_prefix.json", rows)
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=("ids", "prefix", "check-prefix", "train", "eval", "ppl-full"))
    ap.add_argument("--arm", choices=tuple(ARMS), default="bfly")
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--kl", type=float, default=0.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--batch", type=int, default=5)
    ap.add_argument("--tag", default="")
    ap.add_argument("--wiki", choices=("subset", "full"), default="subset")
    ap.add_argument("--dev-only", action="store_true", help="train: evaluate only the dev split (learning-rate sweep)")
    ap.add_argument("--n", type=int, default=8)
    ap.add_argument("--max-steps", type=int, default=0, help="train: stop after this many optimizer steps (smoke test)")
    a = ap.parse_args()
    if a.cmd in ("train", "eval", "ppl-full") and not a.tag:
        a.tag = a.arm
    t0 = time.time()
    rc = {"ids": cmd_ids, "prefix": cmd_prefix, "check-prefix": cmd_check_prefix, "train": cmd_train, "eval": cmd_eval,
          "ppl-full": cmd_ppl_full}[a.cmd](a)
    gc.collect()
    print(f"{a.cmd} done in {time.time() - t0:.0f} s")
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
