#!/usr/bin/env python3
"""Train a skill cartridge (.ecpl) for Qwen4-35B-A3B on a Mac with MLX, with the base model frozen.

The cartridge is a set of Butterfly rotation angles in front of the linear layers of the last layers (default 30-39,
see experiments/qwen4/qwen4_plates.py): DeltaNet in_proj_qkv, in_proj_z, out_proj; attention q, k, v, o; the shared
expert's gate, up, down; and the routed experts' input. The weights are never changed.

Input: JSON Lines, one example per line: {"prompt": "...", "completion": "..."}. The prompt is rendered with the
model's chat template, thinking off (exactly as `ectoquant chat` and the server do); the target is the completion
followed by end-of-turn.

Two passes, so memory stays far below 48 GB:
  1. load the model and save, for every sequence, the hidden state (4 hyper-connection streams) after the frozen
     layers 0 to first-layer - 1, as float32 .npy files in --work (about 32 KiB per token; resumable)
  2. drop those layers from memory, then train the angles on the last layers only, with Adam on the completions'
     next-token cross-entropy and a KL anchor to the base model on general text (WikiText-2 train split). DeltaNet's
     recurrence runs on MLX ops here (its Metal kernel has no gradient) and every layer is recomputed in the backward
     pass (mx.checkpoint), so only one layer's intermediate values are held at a time.
Then the angles are rounded to int8 and written as .ecpl, the file is checked, and held-out exact match is measured
before and after with the cartridge loaded the way the server loads it.

uv run python -B trainer/train_cartridge_qwen4.py --data my_skill.jsonl --out models/cartridges/qwen4-35b-a3b/my_skill.ecpl
uv run python -B trainer/train_cartridge_qwen4.py --data my_skill.jsonl --out /tmp/x.ecpl --estimate 6

--estimate N caches N examples, runs N training steps and prints the time the full run would take, then stops.

A cartridge meant to stack under another one (Shotgun) has to leave the hidden state it hands on close to the base
model's, or the cartridge after it reads inputs it was never trained on. For that: --anchor-hidden adds the relative
change of the hidden state after --last-layer on the anchor sequences to the loss, --code-anchors adds general coding
conversations (standard library functions) to the general text, --anchors-per-step sets how many anchor sequences
every step sees, and --l2 keeps the angles the data does not need near zero. --save-epochs writes checkpoints.
With --estimate, --reference OLD.ecpl prints an earlier cartridge's anchor losses, to calibrate the weights:

uv run python -B trainer/train_cartridge_qwen4.py --data my_skill.jsonl --out models/cartridges/qwen4-35b-a3b/my_skill.ecpl --first-layer 24 --last-layer 33 --strides 256,64,8,1 --lr 3e-3 --epochs 6 --anchor-kl 5 --anchor-hidden 20 --anchors 32 --code-anchors 32 --anchors-per-step 2 --l2 0.02 --save-epochs 2,4,6
"""

from __future__ import annotations

import argparse
import functools
import gc
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.dont_write_bytecode = True
sys.path.insert(0, str(ROOT / "experiments" / "qwen4"))
sys.path.insert(0, str(ROOT / "python"))

MODEL = ROOT / "models" / "qwen4-35b-a3b.ecqf"
IM_END = 248046


class Prompts:
    """The chat template exactly as ectoquant/engine.py renders it, with thinking off."""

    def __init__(self, Q, model: Path) -> None:
        import jinja2

        self.tok, side = Q.tokenizer(model)
        env = jinja2.Environment(extensions=["jinja2.ext.loopcontrols"])

        def raise_exception(msg):
            raise ValueError(msg)

        env.globals["raise_exception"] = raise_exception
        self.tpl = env.from_string(Q.template_text(side))

    def ids(self, text: str) -> list[int]:
        return self.tok.encode(text, add_special_tokens=False).ids

    def example(self, prompt: str, completion: str) -> tuple[int, list[int]]:
        """(prompt length, prompt + completion + end-of-turn token ids)."""
        user = [{"role": "user", "content": prompt}]
        p = self.ids(self.tpl.render(messages=user, add_generation_prompt=True, reasoning_effort="off"))
        full = self.ids(self.tpl.render(messages=user + [{"role": "assistant", "content": completion}],
                                        add_generation_prompt=False, reasoning_effort="off"))
        if full[:len(p)] != p or IM_END not in full[len(p):]:
            raise ValueError("chat template: the prompt is not a prefix of the conversation")
        end = len(p) + full[len(p):].index(IM_END) + 1
        return len(p), full[:end]


def anchor_sequences(prompts: Prompts, n: int, seq: int = 128) -> list[list[int]]:
    """General text for the KL anchor: WikiText-2 *train* split."""
    from datasets import load_dataset

    parts, total = [], 0
    for row in load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="train"):
        t = row["text"].strip()
        if len(t) >= 40:
            parts.append(t)
            total += len(t)
        if total > 8 * n * seq:
            break
    ids = prompts.ids("\n\n".join(parts))
    return [ids[k * seq:(k + 1) * seq] for k in range(n)]


# Standard library modules (PSF license, part of every Python install) whose documented functions become general
# coding conversations for the anchor. difflib and this are left out: the drift measure of
# experiments/revolver_proof/run_arms.py scores their text.
CODE_MODULES = ("base64", "bisect", "calendar", "colorsys", "csv", "fnmatch", "fractions", "glob", "heapq", "html",
                "ipaddress", "keyword", "linecache", "mimetypes", "ntpath", "os", "posixpath", "pprint", "quopri",
                "random", "shlex", "shutil", "statistics", "string", "tempfile", "textwrap", "tokenize", "urllib.parse",
                "uuid", "warnings", "zipfile")


def code_anchor_sequences(prompts: Prompts, n: int, seed: int, seq: int = 256) -> list[list[int]]:
    """General coding prompts for the anchor: "Write a Python function ..." conversations whose answers are documented
    functions of the standard library, rendered with the chat template (thinking off), cut to seq tokens."""
    import ast
    import importlib.util

    tasks = []
    for mod in CODE_MODULES:
        spec = importlib.util.find_spec(mod)
        if spec is None or not spec.origin or not spec.origin.endswith(".py"):
            continue
        src = Path(spec.origin).read_text(encoding="utf-8")
        for node in ast.parse(src).body:
            doc = ast.get_docstring(node) if isinstance(node, ast.FunctionDef) else None
            body = ast.get_source_segment(src, node) or ""
            if not doc or node.name.startswith("_") or not 120 <= len(body) <= 1500:
                continue
            first = doc.strip().splitlines()[0].strip()
            tasks.append((f"Write a Python function named {node.name} for the {mod} module. {first}",
                          f"```python\n{body}\n```"))
    if len(tasks) < n:
        raise SystemExit(f"only {len(tasks)} standard library functions found for {n} code anchors")
    pick = np.random.default_rng(seed + 1).permutation(len(tasks))[:n]
    return [prompts.example(*tasks[k])[1][:seq] for k in sorted(pick)]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--model", type=Path, default=MODEL, help="the .ecqf the cartridge is for (it binds to that file)")
    ap.add_argument("--name", default="")
    ap.add_argument("--repo", default="", help="owner/name of the repository the cartridge is for (picked "
                    "automatically in a clone of it: ectoquant --folder, python/cartridge_select.py)")
    ap.add_argument("--first-layer", type=int, default=30, help="first layer the cartridge covers")
    ap.add_argument("--last-layer", type=int, default=39, help="last layer the cartridge covers (layers after it run "
                    "frozen in pass 2)")
    ap.add_argument("--slot", choices=("all", "mlp", "mixer"), default="all", help="which inputs of those layers: "
                    "mlp (shared and routed experts), mixer (attention and DeltaNet projections), or all")
    ap.add_argument("--strides", default="64,1", help="Butterfly stages per input, as strides (each a power of two "
                    "up to 256), for example 256,64,8,1 for 4 stages")
    ap.add_argument("--target-loss", type=float, default=0.0, help="stop after the epoch whose mean training loss is "
                    "below this (0: run all epochs)")
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--batch", type=int, default=5)
    ap.add_argument("--anchor-kl", type=float, default=1.0, help="0 disables the general-text anchor")
    ap.add_argument("--anchors", type=int, default=16, help="general-text sequences of 128 tokens for the anchor")
    ap.add_argument("--code-anchors", type=int, default=0, help="general coding conversations (standard library "
                    "functions, chat template) added to the anchor set")
    ap.add_argument("--anchors-per-step", type=int, default=1, help="anchor sequences per optimizer step")
    ap.add_argument("--anchor-hidden", type=float, default=0.0, help="weight of the hidden-state anchor: the "
                    "relative squared change, on the anchor sequences, of the hidden state after --last-layer (what "
                    "a cartridge on the layers after it reads); 0 disables it")
    ap.add_argument("--l2", type=float, default=0.0, help="L2 penalty on the angles: adds l2 * sum(theta^2) to the "
                    "loss, so angles the data does not need stay near zero")
    ap.add_argument("--save-epochs", default="", help="also write the cartridge after these epochs, for example "
                    "2,4,6, as <out>_ep<N>.ecpl (no repo in their meta, so Revolver never picks them by itself)")
    ap.add_argument("--reference", type=Path, default=None, help="with --estimate: a cartridge with the same layers "
                    "and strides whose anchor losses and angle sizes are printed for calibration")
    ap.add_argument("--max-len", type=int, default=512, help="examples longer than this many tokens are left out")
    ap.add_argument("--heldout", type=float, default=0.1)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-steps", type=int, default=0, help="stop after this many optimizer steps (smoke test)")
    ap.add_argument("--estimate", type=int, default=0, metavar="N", help="time N examples and N steps, print the "
                    "projected duration, write no cartridge")
    ap.add_argument("--work", type=Path, default=None, help="cache folder (default: <out>.work)")
    ap.add_argument("--meta-json", type=Path, default=None, help="a JSON object whose keys are added to the "
                    "cartridge's metadata, for example the source tree and version it was trained on, so a later "
                    "check can tell when the cartridge is out of date")
    a = ap.parse_args()

    import mlx.core as mx
    import mlx.optimizers as optim
    from mlx.utils import tree_map
    from mlx_lm.models import gated_delta as gd

    import ecq4_format as E4
    import ecqformat as ef
    import mlx_qwen4 as Q
    import qwen4_plates as P

    t_all = time.time()
    work = a.work or a.out.with_suffix(".work")
    work.mkdir(parents=True, exist_ok=True)
    prompts = Prompts(Q, a.model)
    rows = [json.loads(ln) for ln in a.data.read_text(encoding="utf-8").splitlines() if ln.strip()]
    if len(rows) < 8:
        raise SystemExit("need at least 8 examples")
    rng = np.random.default_rng(a.seed)
    order = rng.permutation(len(rows))
    n_ho = max(4, int(round(a.heldout * len(rows))))
    exs, too_long = [], 0
    for j, k in enumerate(order):
        P_len, ids = prompts.example(rows[k]["prompt"], rows[k]["completion"])
        if len(ids) > a.max_len:
            too_long += 1
            continue
        exs.append({"key": f"ex{k:05d}", "P": P_len, "ids": ids, "heldout": j < n_ho})
    use_anchors = a.anchor_kl > 0 or a.anchor_hidden > 0
    anchors = anchor_sequences(prompts, a.anchors) if use_anchors else []
    code_anchors = code_anchor_sequences(prompts, a.code_anchors, a.seed) if use_anchors and a.code_anchors else []
    anchors = [s for pair in zip(anchors, code_anchors) for s in pair] + anchors[len(code_anchors):] + \
        code_anchors[len(anchors):]  # general text and code alternate
    train = [e for e in exs if not e["heldout"]]
    held = [e for e in exs if e["heldout"]]
    print(f"{len(train)} training and {len(held)} held-out examples ({too_long} longer than {a.max_len} tokens left "
          f"out), {len(anchors)} anchor sequences ({len(code_anchors)} of them code)", flush=True)

    L0 = a.first_layer
    rd_check = E4.Reader(a.model)
    if not all("sha256" in t for t in rd_check.tensors.values()):
        raise SystemExit(f"refusing to train on {a.model.name}: base .ecqf lacks per-tensor sha256 hashes")
    cfg = rd_check.manifest["config"]
    if L0 < 1 or any(i + 1 in cfg["ple_layer_ids"] for i in range(L0, cfg["num_hidden_layers"])):
        raise SystemExit(f"--first-layer must be above the n-gram (PLE) layers {[i - 1 for i in cfg['ple_layer_ids']]}: "
                         "they read token ids, which pass 2 does not keep")
    data_sig = hashlib.sha256(json.dumps([e["ids"] for e in exs] + anchors).encode()).hexdigest()[:16]
    cache = work / f"prefix_L{L0}_{data_sig}"
    cache.mkdir(exist_ok=True)
    jobs = [(e["key"], e["ids"]) for e in exs] + [(f"anc{k:02d}", s) for k, s in enumerate(anchors)]
    n_anchor = min(len(anchors), max(4, a.anchors_per_step)) if a.estimate else len(anchors)
    if a.estimate:  # the first N training examples, 2 held-out ones and a few anchor sequences
        jobs = [(e["key"], e["ids"]) for e in train[:a.estimate] + held[:2]] + jobs[len(exs):len(exs) + n_anchor]
    t0 = time.time()
    model, rd, load_s = Q.load(a.model)
    print(f"model loaded in {load_s:.0f} s; memory in use {mx.get_active_memory() / 2**30:.1f} GiB", flush=True)

    # ---------------------------------------------------------------- pass 1: frozen layers 0 .. L0 - 1
    todo = [(k, s) for k, s in jobs if not (cache / f"{k}.npy").exists()]
    t1, cached_tokens = time.time(), 0
    for n, (k, s) in enumerate(todo):
        ids_np = np.array([s], dtype=np.int64)
        h = mx.tile(model.embed_tokens(mx.array(ids_np.astype(np.int32))).astype(mx.float32), (1, 1, model.a.hc_count))
        for i in range(L0):
            h = model.layers[i](h, ids_np, None)
        np.save(cache / f"{k}.npy", np.array(h[0].astype(mx.float32)))
        cached_tokens += len(s)
        if n % 50 == 0:
            print(f"frozen layers 0-{L0 - 1}: {n + 1}/{len(todo)}, {time.time() - t1:.0f} s", flush=True)
    cache_s = time.time() - t1
    for i in range(L0):
        model.layers[i] = None
    model.embed_tokens = None
    gc.collect()
    mx.clear_cache()
    print(f"layers 0-{L0 - 1} dropped; memory in use {mx.get_active_memory() / 2**30:.1f} GiB", flush=True)

    # ---------------------------------------------------------------- pass 2: train the plates on L0 .. 39
    strides = [int(x) for x in a.strides.split(",")]
    plates = P.Plates(model, rd)
    names = sorted(t[0] for t in P.targets(model, L0, a.last_layer, a.slot))
    bad = [n for n in names if any(t < 1 or plates.dim(n) % (2 * t) for t in strides)]
    if bad or not names:
        raise SystemExit(f"--strides {a.strides} do not fit {bad[0]} (width {plates.dim(bad[0])})" if bad else
                         "no inputs in that layer range and slot")
    for n in names:
        plates.wrap(n).set_train(None, strides)
    by_layer = {i: [n for n in names if n.startswith(f"layers.{i}.")] for i in range(L0, model.a.num_hidden_layers)}
    prm = {n: mx.zeros((len(strides), plates.dim(n) // 2)) for n in names}
    n_angles = sum(int(p.size) for p in prm.values())
    print(f"{len(names)} plated inputs (layers {L0}-{a.last_layer}, slot {a.slot}, strides {strides}), {n_angles} "
          "angles", flush=True)
    kernel_update = Q.gated_delta_update
    ops_update = functools.partial(gd.gated_delta_update, use_kernel=False)

    def layer_step(i):
        L, mods = model.layers[i], [plates.mods[n] for n in by_layer[i]]
        if not mods:  # frozen layer after the cartridge's range: still recomputed in backward, to save memory
            return mx.checkpoint(lambda h: L(h, None, None))

        def f(h, *ths):
            for m, th in zip(mods, ths):
                m.set_train(th)
            return L(h, None, None)

        return mx.checkpoint(f)

    steps = {i: layer_step(i) for i in by_layer}

    last = a.last_layer

    def through(p, key, upto):
        """Hidden state (4 streams) after layers L0 .. upto for a cached sequence; p None means no rotation."""
        h = mx.array(np.load(cache / f"{key}.npy"))[None]
        for i in by_layer:
            if i > upto:
                break
            ths = [p[n] if p is not None else mx.zeros_like(prm[n]) for n in by_layer[i]]
            h = steps[i](h, *ths)
        return h

    def head(h, rows=None):
        """The frozen layers after --last-layer, then the logits (rows: positions to score)."""
        for i in by_layer:
            if i > last:
                h = steps[i](h)
        h = model.hyper_connection_mixer(h)[0]
        if rows is not None:
            h = h[rows[0]:rows[1]]
        return model.lm_head(h.astype(Q.DT)).astype(mx.float32)

    def top(p, key, rows=None):
        return head(through(p, key, last), rows)

    def ce(p, e):
        lg = top(p, e["key"], (e["P"] - 1, len(e["ids"]) - 1))
        t = mx.array(e["ids"][e["P"]:])
        return mx.mean(mx.logsumexp(lg, axis=-1) - mx.take_along_axis(lg, t[:, None], axis=-1)[:, 0])

    def logp(p, key):
        lg = top(p, key)
        return lg - mx.logsumexp(lg, axis=-1, keepdims=True)

    def anchor(p, key, base_lp, base_h):
        """(weighted anchor loss, KL to the base logits, relative squared change of the hidden state after --last-layer)."""
        h = through(p, key, last)
        rel = mx.sum(mx.square(h - base_h)) / mx.sum(mx.square(base_h)) if base_h is not None else mx.array(0.0)
        kl_v = mx.array(0.0)
        if base_lp is not None:
            lg = head(h)
            kl_v = mx.mean(mx.sum(mx.exp(base_lp) * (base_lp - (lg - mx.logsumexp(lg, axis=-1, keepdims=True))), axis=-1))
        return a.anchor_kl * kl_v + a.anchor_hidden * rel, kl_v, rel

    def exact(e) -> tuple[bool, float]:
        """Teacher-forced argmax match over all completion tokens with the cartridge set on the plates."""
        for m in plates.mods.values():
            m.set_train(None)
        h = mx.array(np.load(cache / f"{e['key']}.npy"))[None]
        for i in by_layer:
            h = model.layers[i](h, None, None)
        lg = model.lm_head(model.hyper_connection_mixer(h)[0, e["P"] - 1:-1].astype(Q.DT))
        m = np.array(mx.argmax(lg, axis=-1)) == np.array(e["ids"][e["P"]:])
        return bool(m.all()), float(m.mean())

    Q.gated_delta_update = kernel_update
    eval_set = held[:2] if a.estimate else held
    t2 = time.time()
    before = [exact(e) for e in eval_set]
    eval_s = (time.time() - t2) / max(len(eval_set), 1)
    print(f"held-out teacher-forced exact match before training: {sum(x[0] for x in before)}/{len(eval_set)}", flush=True)
    Q.gated_delta_update = ops_update
    anc_keys = [f"anc{k:02d}" for k in range(n_anchor)]
    base_h = {}
    if a.anchor_hidden > 0:  # the base model's hidden state after --last-layer on every anchor sequence
        for k in anc_keys:
            f = cache / f"{k}.base_L{last}.npy"
            if not f.exists():
                np.save(f, np.array(through(None, k, last)[0]))
            base_h[k] = f

    def anchor_targets(key):
        bl = logp(None, key) if a.anchor_kl > 0 else None
        bh = mx.array(np.load(base_h[key]))[None] if key in base_h else None
        mx.eval([x for x in (bl, bh) if x is not None])
        return bl, bh

    def angle_stats(p) -> dict:
        v = np.concatenate([np.abs(np.array(x, dtype=np.float32)).ravel() for x in p.values()])
        return {"rms": round(float(np.sqrt(np.mean(v ** 2))), 4), "max": round(float(v.max()), 4)}

    vg_ce, vg_anchor = mx.value_and_grad(ce), mx.value_and_grad(anchor)
    calibration = {}
    if a.estimate:  # gradient sizes at the start, to choose --l2; and the reference cartridge's anchor losses
        g = vg_ce(prm, train[0])[1]
        gn = float(np.sqrt(sum(float(mx.sum(mx.square(x))) for x in g.values())))
        calibration = {"ce_grad_norm_at_start": round(gn, 5), "l2_grad_norm_per_unit_l2_at_rms_0.1":
                       round(2 * 0.1 * float(np.sqrt(n_angles)), 2),
                       "l2_for_equal_norms_at_rms_0.1": round(gn / (2 * 0.1 * float(np.sqrt(n_angles))), 6)}
        if a.reference:
            ref = {pl.name: pl for pl in ef.read_ecpl(a.reference.read_bytes())["plates"]}
            rp = {}
            for n in names:
                if n in ref and list(ref[n].strides) != strides:
                    raise SystemExit(f"--reference {a.reference.name}: {n} has strides {list(ref[n].strides)}")
                rp[n] = (mx.array((np.frombuffer(ref[n].q, dtype=np.int8).astype(np.float32) * ref[n].scale)
                                  .reshape(len(strides), -1)) if n in ref else mx.zeros_like(prm[n]))
            rows = [[float(x) for x in anchor(rp, k, *anchor_targets(k))[1:]] for k in anc_keys]
            calibration["reference"] = {"cartridge": a.reference.name, "angles": angle_stats(rp),
                                        "anchor_kl_mean": round(float(np.mean([r[0] for r in rows])), 5),
                                        "hidden_rel_change_mean": round(float(np.mean([r[1] for r in rows])), 6)}
        print(json.dumps({"calibration": calibration}, indent=1), flush=True)
    opt = optim.Adam(learning_rate=a.lr)
    step, anc_i, t0, seen, losses, anc_log, anc_s = 0, 0, time.time(), 0, [], [], 0.0
    mx.reset_peak_memory()
    pool = train[:a.estimate] if a.estimate else train
    batch = 1 if a.estimate else a.batch
    epoch_loss, epoch_stats, checkpoints = [], [], []
    save_epochs = {int(x) for x in a.save_epochs.split(",") if x.strip()}
    meta = {"name": a.name or a.out.stem, "trainer": "trainer/train_cartridge_qwen4.py", "examples": len(train),
            "heldout": len(held), "first_layer": L0, "last_layer": last, "slot": a.slot, "strides": strides,
            "lr": a.lr, "epochs": a.epochs, "anchor_kl": a.anchor_kl, "anchor_hidden": a.anchor_hidden,
            "anchors": a.anchors, "code_anchors": len(code_anchors), "anchors_per_step": a.anchors_per_step,
            "l2": a.l2, "seed": a.seed, "max_len": a.max_len, "data_sha256_16": data_sig}
    if a.meta_json:
        extra = json.loads(a.meta_json.read_text(encoding="utf-8"))
        meta.update({k: v for k, v in extra.items() if k not in meta})
    for ep in range(1, (1 if a.estimate else a.epochs) + 1):
        perm = rng.permutation(len(pool))
        n_before, a_before = len(losses), len(anc_log)
        for b0 in range(0, len(perm), batch):
            idx = perm[b0:b0 + batch]
            acc = None
            for j in idx:
                lv, g = vg_ce(prm, pool[j])
                g = tree_map(lambda x: x / len(idx), g)
                acc = g if acc is None else tree_map(lambda x, y: x + y, acc, g)
                mx.eval(acc)
                losses.append(float(lv))
                seen += 1
            k_step, t_a = min(a.anchors_per_step, n_anchor), time.time()
            for _ in range(k_step):
                key = anc_keys[anc_i % n_anchor]
                anc_i += 1
                (_, kl_v, rel), g = vg_anchor(prm, key, *anchor_targets(key))
                acc = tree_map(lambda x, y: x + y / k_step, acc, g)
                mx.eval(acc)
                anc_log.append((float(kl_v), float(rel)))
            anc_s += time.time() - t_a
            if a.l2 > 0:
                acc = tree_map(lambda x, y: x + 2 * a.l2 * y, acc, prm)
            prm = opt.apply_gradients(acc, prm)
            mx.eval(prm)
            step += 1
            if step % 10 == 0 or a.estimate:
                tail = np.mean(anc_log[-20:], axis=0) if anc_log else (0.0, 0.0)
                print(f"  epoch {ep} step {step}: loss {np.mean(losses[-50:]):.4f}, anchor KL {tail[0]:.4f}, hidden "
                      f"change {tail[1]:.5f}, {time.time() - t0:.0f} s, peak memory {mx.get_peak_memory() / 2**30:.1f} "
                      "GiB", flush=True)
            if a.max_steps and step >= a.max_steps:
                break
        if a.max_steps and step >= a.max_steps:
            break
        epoch_loss.append(round(float(np.mean(losses[n_before:])), 4))
        stats = {"epoch": ep, "loss": epoch_loss[-1], "angles": angle_stats(prm), "seconds": round(time.time() - t0)}
        if len(anc_log) > a_before:
            ea = np.mean(anc_log[a_before:], axis=0)
            stats.update(anchor_kl=round(float(ea[0]), 5), hidden_rel_change=round(float(ea[1]), 6))
        epoch_stats.append(stats)
        print(f"epoch {ep}: {json.dumps(stats)}", flush=True)
        if ep in save_epochs and not a.estimate:
            ck = a.out.with_name(f"{a.out.stem}_ep{ep}.ecpl")
            ck.parent.mkdir(parents=True, exist_ok=True)
            ck.write_bytes(P.build(prm, plates.fp, {**meta, "name": ck.stem, "checkpoint_of": a.out.stem,
                                                     "epochs_run": ep, "epoch_loss": list(epoch_loss)}, strides))
            checkpoints.append((ep, ck))
            print(f"wrote checkpoint {ck.name}", flush=True)
        if a.target_loss and epoch_loss[-1] < a.target_loss:
            print(f"below --target-loss {a.target_loss}; stopping", flush=True)
            break
    train_s = time.time() - t0
    Q.gated_delta_update = kernel_update
    for m in plates.mods.values():
        m.set_train(None)

    if a.estimate:
        per_tok_cache = cache_s / max(cached_tokens, 1)
        all_tokens = sum(len(s) for _, s in [(e["key"], e["ids"]) for e in exs] + [(0, s) for s in anchors])
        per_ex = (train_s - anc_s) / max(seen, 1)
        per_anc = anc_s / max(len(anc_log), 1)
        n_steps = a.epochs * -(-len(train) // a.batch)
        n_ck = len({int(x) for x in a.save_epochs.split(",") if x.strip()} - {a.epochs})
        est = {"load_s": load_s, "cache_s": per_tok_cache * all_tokens if cached_tokens else None,
               "train_s": per_ex * a.epochs * len(train) + n_steps * min(a.anchors_per_step, len(anchors)) * per_anc,
               "eval_s": (2 + n_ck) * eval_s * len(held)}
        total = sum(v for v in est.values() if v)
        print(json.dumps({"seconds_per_training_example": round(per_ex, 2), "seconds_per_anchor": round(per_anc, 2),
                          "cache_seconds_per_token": round(per_tok_cache, 5),
                          "peak_memory_gib": round(mx.get_peak_memory() / 2**30, 1), "projected_minutes":
                          {k: round(v / 60, 1) for k, v in est.items() if v is not None}, "projected_total_minutes":
                          round(total / 60, 1)}, indent=1), flush=True)
        return 0

    meta.update(epochs_run=len(epoch_loss), epoch_loss=epoch_loss, steps=step)
    if a.repo:
        meta["repo"] = a.repo.lower()
    blob = P.build(prm, plates.fp, meta, strides)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_bytes(blob)
    plates.set([a.out])
    after = [exact(e) for e in held]
    plates.clear()
    ck_rows = []
    for ep, ck in checkpoints:  # after training, so no checkpoint's stages are ever on the plates while angles train
        if ep == len(epoch_loss):
            ck_after = after
        else:
            plates.set([ck])
            ck_after = [exact(e) for e in held]
            plates.clear()
        ck_rows.append({"epoch": ep, "file": ck.name, "held_out_exact": sum(x[0] for x in ck_after),
                        "held_out_token_acc": round(float(np.mean([x[1] for x in ck_after])), 4)})
    rep = {"out": a.out.name, "bytes": len(blob), "plated_inputs": len(names), "angles": n_angles,
           "held_out_teacher_forced_exact_before": sum(x[0] for x in before),
           "held_out_teacher_forced_exact_after": sum(x[0] for x in after),
           "held_out": len(held), "held_out_token_acc_before": float(np.mean([x[1] for x in before])),
           "held_out_token_acc_after": float(np.mean([x[1] for x in after])), "final_loss": float(np.mean(losses[-50:])),
           "epochs": epoch_stats, "checkpoints": ck_rows,
           "peak_memory_gib": round(mx.get_peak_memory() / 2**30, 1), "load_seconds": round(load_s, 1),
           "cache_seconds": round(cache_s, 1), "train_seconds": round(train_s, 1),
           "total_seconds": round(time.time() - t_all, 1), "meta": meta}
    a.out.with_suffix(".report.json").write_text(json.dumps(rep, indent=1), encoding="utf-8")
    print(json.dumps({k: v for k, v in rep.items() if k != "meta"}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
