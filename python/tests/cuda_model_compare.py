#!/usr/bin/env python3
"""CUDA Phase 2: compare the native CUDA forward pass (`ecq_cuda generate --dump`) against Hugging Face transformers.

The reference is the upstream `Qwen3_5ForCausalLM` (transformers modeling_qwen3_5) built from the config.json
sidecar's text_config on the meta device, with its weights replaced by the .ecqf contents:
  * every qlinear by RefQLinear: signs, Sylvester Hadamard, plate (if any), and on the fly dequant, all float32 torch,
    self checked against the float64 spec reference of cuda_qlinear_compare.py before use;
  * model.embed_tokens by the int8 rows times their f16 scale;
  * every dense tensor converted to float32.
Everything runs in float32 with TF32 off and eager attention, offline. HF uses its torch fallbacks for the conv and
the gated delta rule (chunked for prefill, recurrent for cached decode), which differ in formulation from the
engine's kernels.

Subcommands (run the engine and the reference one after the other, never together on the GPU):
  longctx    long prompt check: the engine --logits-out rows of one or more runs against a teacher forced pass that
             keeps only those rows, plus HF greedy with its cache (no per stage rows, so prompts past 4096 fit)
  ids        tokenize a prompt (chat template, thinking off) into an ids file for `ecq_cuda generate --ids-file`
  reference  teacher forced pass over prompt + the engine's generated tokens, with per stage rows, plus an
             independent HF greedy run with the cache (its logits give the HF prefill versus decode noise floor)
  compare    CPU only: score one or more engine dump directories against the reference, with thresholds fixed below

  python -B python/tests/cuda_model_compare.py ids --model-dir M --prompt TEXT --out ids.txt
  python -B python/tests/cuda_model_compare.py reference --model M.ecqf --ids-file ids.txt --engine-dump D --out R
  python -B python/tests/cuda_model_compare.py compare --ref R --dump D [--dump D2 ...] --report out.json
  python -B python/tests/cuda_model_compare.py longctx --model M.ecqf --ids-file ids.txt --engine-json RUN.json
      --engine-logits RUN.f32 [--engine-json ... --engine-logits ...] [--attn eager|sdpa] [--stop IDS] --report out.json
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

import numpy as np  # noqa: E402
import torch  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cuda_qlinear_compare as cq  # noqa: E402

# Pass criteria, fixed before any engine output was compared.
STAGE_REL = 1e-3      # every stage row block: max|engine - ref| / max|ref|
LOGIT_TOP10 = 1e-2    # logits: max abs diff over the reference top 10 of every row (the Metal milestone 3 gate)
LOGIT_ALL = 5e-2      # logits: max abs diff over the whole vocabulary of every row
SELFCHECK = 1e-4      # RefQLinear against the float64 spec reference (the Phase 1 threshold)

torch.set_grad_enabled(False)


# ------------------------------------------------------------------------------------------- reference modules

class RefQLinear(torch.nn.Module):
    """y = dequant(W) applied to rotate(x), float32, weights unpacked per row chunk so only packed data stays resident."""

    def __init__(self, rd: cq.Reader, d: dict, dev: torch.device) -> None:
        super().__init__()
        self.inp, self.out, self.bits, self.gs, self.B = d["in"], d["out"], d["bits"], d["group_size"], d["block_size"]
        words = np.ascontiguousarray(rd.raw(d["qweight"])).view(np.int32)
        self.words = torch.from_numpy(words).to(dev)
        self.scales = torch.from_numpy(rd.f32(d["scales"]).reshape(self.out, -1)).to(dev)
        self.zeros = torch.from_numpy(rd.f32(d["zeros"]).reshape(self.out, -1)).to(dev)
        self.signs = cq.spec_signs(rd, d).to(torch.float32).to(dev)
        self.H = cq.spec_hadamard(self.B).to(torch.float32).to(dev)
        th = rd.f32(d["phase_theta"]).copy() if d.get("phase_theta") else None
        self.theta = torch.from_numpy(th).to(dev) if th is not None and np.any(th != 0) else None
        self.strides = list(d["phase_strides"])
        o = torch.arange(self.inp, dtype=torch.int64, device=dev) * self.bits
        self.wi, self.sh = o >> 5, o & 31
        self.step = max(1, (1 << 23) // self.inp)

    def rotate(self, x: torch.Tensor) -> torch.Tensor:
        xs = x * self.signs
        xr = (xs.reshape(-1, self.inp // self.B, self.B) @ self.H).reshape(xs.shape)
        if self.theta is None:
            return xr
        cur = xr
        for k, t in enumerate(self.strides):
            v = cur.reshape(cur.shape[0], self.inp // (2 * t), 2, t)
            a, b = v[:, :, 0, :], v[:, :, 1, :]
            th = self.theta[k].reshape(self.inp // (2 * t), t)
            c, s = torch.cos(th), torch.sin(th)
            cur = torch.stack([c * a - s * b, s * a + c * b], dim=2).reshape(cur.shape)
        return cur

    def dequant(self, r0: int, r1: int) -> torch.Tensor:
        w = self.words[r0:r1].to(torch.int64) & 0xFFFFFFFF
        w = torch.cat([w, torch.zeros_like(w[:, :1])], dim=1)
        q = ((w[:, self.wi] >> self.sh) | (w[:, self.wi + 1] << (32 - self.sh))) & ((1 << self.bits) - 1)
        g = q.to(torch.float32).reshape(r1 - r0, self.inp // self.gs, self.gs)
        return (g * self.scales[r0:r1, :, None] + self.zeros[r0:r1, :, None]).reshape(r1 - r0, self.inp)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        shape = x.shape
        xr = self.rotate(x.reshape(-1, self.inp).to(torch.float32))
        ys = [xr @ self.dequant(r, min(self.out, r + self.step)).T for r in range(0, self.out, self.step)]
        return torch.cat(ys, dim=-1).reshape(*shape[:-1], self.out)


class RefInt8Embedding(torch.nn.Module):
    def __init__(self, rd: cq.Reader, d: dict, dev: torch.device) -> None:
        super().__init__()
        self.q = torch.from_numpy(np.ascontiguousarray(rd.raw(d["weight_q"]))).to(dev)
        self.s = torch.from_numpy(rd.f32(d["weight_scale"]).reshape(-1)).to(dev)

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        return self.q[ids].to(torch.float32) * self.s[ids][..., None]


def build_reference(model_path: Path, config_path: Path, dev: torch.device, attn: str = "eager"):
    from transformers import Qwen3_5ForCausalLM, Qwen3_5TextConfig
    from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5TextRotaryEmbedding

    rd = cq.Reader(model_path)
    tc = json.loads(config_path.read_text(encoding="utf-8"))["text_config"]
    mt = rd.manifest["text_config"]
    for k in ("num_hidden_layers", "hidden_size", "intermediate_size", "vocab_size", "num_attention_heads",
              "num_key_value_heads", "head_dim", "linear_num_key_heads", "linear_num_value_heads",
              "linear_key_head_dim", "linear_value_head_dim", "linear_conv_kernel_dim", "layer_types"):
        if tc.get(k) != mt.get(k):
            raise SystemExit(f"config.json text_config.{k} = {tc.get(k)} differs from the manifest {mt.get(k)}")
    cfg = Qwen3_5TextConfig(**tc)
    cfg._attn_implementation = attn
    cfg.dtype = torch.float32
    with torch.device("meta"):
        model = Qwen3_5ForCausalLM(cfg)
    for name, d in rd.manifest["modules"].items():
        if d["type"] == "qlinear":
            model.set_submodule(name, RefQLinear(rd, d, dev))
        elif d["type"] == "int8_embedding":
            model.set_submodule(name, RefInt8Embedding(rd, d, dev))
        elif d["type"] == "dense":
            parent, _, leaf = name.rpartition(".")
            t = torch.from_numpy(rd.f32(d["tensor"]).copy()).to(dev)
            setattr(model.get_submodule(parent), leaf, torch.nn.Parameter(t, requires_grad=False))
        else:
            raise SystemExit(f"module {name}: type {d['type']} is not handled by the reference")
    model.model.rotary_emb = Qwen3_5TextRotaryEmbedding(cfg).to(dev)
    left = [n for n, t in list(model.named_parameters()) + list(model.named_buffers()) if t.device.type == "meta"]
    if left:
        raise SystemExit(f"tensors left without .ecqf data: {left[:8]} ({len(left)} in all)")
    return model.eval(), rd, cfg


def selfcheck(rd: cq.Reader, model, cfg) -> list[dict]:
    full = cfg.layer_types.index("full_attention")
    lin = cfg.layer_types.index("linear_attention")
    names = [f"model.layers.{lin}.linear_attn.in_proj_qkv", f"model.layers.{lin}.mlp.down_proj",
             f"model.layers.{full}.self_attn.q_proj", f"model.layers.{full}.self_attn.o_proj"]
    out, g = [], np.random.default_rng(0)
    for n in names:
        d = rd.manifest["modules"][n]
        x = g.standard_normal((3, d["in"])).astype(np.float32)
        th = rd.f32(d["phase_theta"]).copy() if d.get("phase_theta") else None
        ref = cq.spec_qlinear(rd, d, x, th)
        got = model.get_submodule(n)(torch.from_numpy(x).to(model.lm_head.words.device)).cpu().numpy()
        err = float(np.max(np.abs(got.astype(np.float64) - ref)))
        out.append({"module": n, "bits": d["bits"], "max_abs": err, "pass": err < SELFCHECK})
        print(f"  selfcheck {n} ({d['bits']}-bit): max abs {err:.3e}")
    return out


# ------------------------------------------------------------------------------------------- subcommands

def cmd_ids(a) -> int:
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(a.model_dir)
    msgs = [{"role": "user", "content": a.prompt}]
    ids = tok.apply_chat_template(msgs, add_generation_prompt=True, enable_thinking=False, tokenize=True)
    if isinstance(ids, dict) or hasattr(ids, "keys"):
        ids = ids["input_ids"]
    Path(a.out).write_text(",".join(str(int(i)) for i in ids) + "\n", encoding="utf-8")
    stop = tok.convert_tokens_to_ids(tok.eos_token)
    print(f"{len(ids)} prompt tokens -> {a.out}")
    print(f"the chat turn ends at {tok.eos_token} (id {stop}): pass ecq_cuda generate --stop {stop}")
    return 0


def read_ids(p: str) -> list[int]:
    return [int(t) for t in Path(p).read_text(encoding="utf-8").replace(",", " ").split()]


def cmd_reference(a) -> int:
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")
    dev = torch.device("cuda")
    model_path = Path(a.model)
    config_path = Path(a.config) if a.config else model_path.parent / "config.json"
    prompt = read_ids(a.ids_file)
    meta = json.loads((Path(a.engine_dump) / "meta.json").read_text(encoding="utf-8"))
    if meta["prompt_tokens"] != len(prompt):
        raise SystemExit("the engine dump was made from a different prompt")
    gen = [int(t) for t in meta["generated"]]
    t0 = time.perf_counter()
    model, rd, cfg = build_reference(model_path, config_path, dev)
    print(f"reference built in {time.perf_counter() - t0:.1f} s")
    checks = selfcheck(rd, model, cfg)
    if not all(c["pass"] for c in checks):
        raise SystemExit("RefQLinear self check failed; the reference is not trusted")

    # Teacher forced pass over prompt + the engine's tokens (the last generated token is never fed back).
    seq = prompt + gen[:-1]
    rows: dict[str, torch.Tensor] = {}
    hooks = []
    layers = model.model.layers

    def keep(tag):
        return lambda m, i, o: rows.__setitem__(tag, (o[0] if isinstance(o, tuple) else o).detach())

    hooks.append(model.model.embed_tokens.register_forward_hook(keep("embed")))
    for i, layer in enumerate(layers):
        mixer = layer.linear_attn if cfg.layer_types[i] == "linear_attention" else layer.self_attn
        hooks.append(layer.register_forward_pre_hook(
            lambda m, args, kw, i=i: rows.__setitem__(f"_in{i}", (args[0] if args else kw["hidden_states"]).detach()),
            with_kwargs=True))
        hooks.append(mixer.register_forward_hook(keep(f"_mixer{i}")))
        hooks.append(layer.register_forward_hook(keep(f"L{i:02d}_out")))
    hooks.append(model.model.norm.register_forward_hook(keep("norm")))
    ids = torch.tensor([seq], device=dev)
    pos = torch.arange(len(seq), device=dev)[None]
    t0 = time.perf_counter()
    logits = model(input_ids=ids, position_ids=pos, use_cache=False, logits_to_keep=0).logits[0]
    torch.cuda.synchronize()
    print(f"teacher forced pass over {len(seq)} tokens in {time.perf_counter() - t0:.1f} s")
    for h in hooks:
        h.remove()
    out = {"embed": rows["embed"][0], "norm": rows["norm"][0], "logits": logits}
    for i in range(cfg.num_hidden_layers):
        out[f"L{i:02d}_mix"] = (rows[f"_in{i}"] + rows[f"_mixer{i}"])[0]
        out[f"L{i:02d}_out"] = rows[f"L{i:02d}_out"][0]
    arrays = {k: v.float().cpu().numpy() for k, v in out.items()}

    # Independent HF greedy with its own cache: prefill, then one token per step.
    from transformers import DynamicCache
    cache = DynamicCache(config=model.config)
    p = len(prompt)
    lg = model(input_ids=torch.tensor([prompt], device=dev), position_ids=torch.arange(p, device=dev)[None],
               past_key_values=cache, use_cache=True, logits_to_keep=1).logits[0, -1]
    hf_logits, hf_tok = [lg.float().cpu().numpy()], [int(lg.argmax())]
    for k in range(len(gen) - 1):
        lg = model(input_ids=torch.tensor([[hf_tok[-1]]], device=dev), position_ids=torch.tensor([[p + k]], device=dev),
                   past_key_values=cache, use_cache=True, logits_to_keep=1).logits[0, -1]
        hf_logits.append(lg.float().cpu().numpy())
        hf_tok.append(int(lg.argmax()))
    peak = torch.cuda.max_memory_allocated() / 2**20

    od = Path(a.out)
    od.mkdir(parents=True, exist_ok=True)
    np.savez(od / "ref.npz", **arrays, hf_decode_logits=np.stack(hf_logits))
    info = {"prompt": prompt, "engine_generated": gen, "hf_greedy": hf_tok, "selfcheck": checks,
            "torch": torch.__version__, "transformers": __import__("transformers").__version__,
            "device": torch.cuda.get_device_name(0), "reference_peak_mib": round(peak, 1),
            "attn_implementation": "eager", "dtype": "float32", "tf32": False}
    (od / "ref.json").write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")
    same = sum(1 for x, y in zip(gen, hf_tok) if x == y) if gen == hf_tok else next(
        i for i, (x, y) in enumerate(zip(gen, hf_tok)) if x != y)
    print(f"HF greedy {'matches' if gen == hf_tok else 'differs from'} the engine tokens ({same}/{len(gen)} agree"
          f"{'' if gen == hf_tok else ' before the first difference'}); reference peak {peak:.0f} MiB")
    return 0


def rel_err(e: np.ndarray, r: np.ndarray) -> tuple[float, float]:
    d = np.abs(e.astype(np.float64) - r.astype(np.float64))
    return float(d.max() / max(np.abs(r).max(), 1e-30)), float(d.max())


def logit_stats(e: np.ndarray, r: np.ndarray) -> dict:
    top = np.argsort(-r, axis=1)[:, :10]
    d = np.abs(e.astype(np.float64) - r.astype(np.float64))
    srt = np.sort(r, axis=1)
    return {"rows": int(r.shape[0]), "max_abs_all": float(d.max()),
            "max_abs_top10": float(np.take_along_axis(d, top, axis=1).max()),
            "argmax_equal": int(np.sum(e.argmax(1) == r.argmax(1))),
            "min_ref_top2_margin": float((srt[:, -1] - srt[:, -2]).min())}


def score_dump(dump: Path, ref: dict, info: dict) -> dict:
    meta = json.loads((dump / "meta.json").read_text(encoding="utf-8"))
    P, H, V = meta["prompt_tokens"], meta["hidden"], meta["vocab"]
    if not meta["all_logits"]:
        raise SystemExit(f"{dump}: run the engine with --all-logits for a comparison")
    if [int(t) for t in meta["generated"]] != info["engine_generated"]:
        raise SystemExit(f"{dump}: generated tokens differ from the dump the reference was built for")
    nd = len(meta["generated"]) - 1
    stages, worst = [], 0.0
    tags = ["embed"] + [f"L{i:02d}_{s}" for i in range(meta["layers"]) for s in ("mix", "out")] + ["norm"]
    for phase, pre, lo, hi in (("prefill", "", 0, P), ("decode", "dec_", P, P + nd)):
        if hi == lo:
            continue
        for t in tags:
            e = np.fromfile(dump / f"{pre}{t}.f32", dtype=np.float32).reshape(-1, H)
            r = ref[t][lo:hi]
            if e.shape != r.shape:
                raise SystemExit(f"{dump}/{pre}{t}.f32: {e.shape} rows, the reference has {r.shape}")
            rel, mx = rel_err(e, r)
            worst = max(worst, rel)
            stages.append({"phase": phase, "stage": t, "rel": rel, "max_abs": mx, "pass": rel < STAGE_REL})
    pl = np.fromfile(dump / "logits.f32", dtype=np.float32).reshape(-1, V)
    dl = np.fromfile(dump / "dec_logits.f32", dtype=np.float32).reshape(-1, V) if nd else np.zeros((0, V), np.float32)
    lp, ld = logit_stats(pl, ref["logits"][:P]), logit_stats(dl, ref["logits"][P:P + nd]) if nd else None
    ok_logits = all(s is None or (s["max_abs_top10"] < LOGIT_TOP10 and s["max_abs_all"] < LOGIT_ALL
                                  and s["argmax_equal"] == s["rows"]) for s in (lp, ld))
    first = next((i for i, row in enumerate(stages) if not row["pass"]), None)
    greedy_ok = info["engine_generated"] == info["hf_greedy"]
    return {"dump": dump.name, "max_chunk": meta["max_chunk"], "prompt_tokens": P, "decode_rows": nd,
            "worst_stage_rel": worst, "first_failing_stage": None if first is None else stages[first],
            "prefill_logits": lp, "decode_logits": ld, "greedy_equal_hf": greedy_ok,
            "pass": all(s["pass"] for s in stages) and ok_logits and greedy_ok, "stages": stages}


def cmd_compare(a) -> int:
    rdir = Path(a.ref)
    info = json.loads((rdir / "ref.json").read_text(encoding="utf-8"))
    ref = dict(np.load(rdir / "ref.npz"))
    gen, hf = info["engine_generated"], info["hf_greedy"]
    P = len(info["prompt"])
    agree = next((i for i, (x, y) in enumerate(zip(gen, hf)) if x != y), len(gen))
    # HF against itself: cached prefill and decode logits against the teacher forced rows, over the agreeing prefix.
    floor = logit_stats(ref["hf_decode_logits"][:agree], ref["logits"][P - 1:P - 1 + agree]) if agree else None
    tf_rows = ref["logits"][P - 1:P - 1 + len(gen)]
    srt = np.sort(tf_rows, axis=1)
    margins = (srt[:, -1] - srt[:, -2]).astype(np.float64)
    runs = [score_dump(Path(d), ref, info) for d in a.dump]
    cross = None
    if len(runs) > 1:
        d0, d1 = Path(a.dump[0]), Path(a.dump[1])
        worst = 0.0
        for f in sorted(p.name for p in d0.glob("*.f32")):
            e0, e1 = np.fromfile(d0 / f, dtype=np.float32), np.fromfile(d1 / f, dtype=np.float32)
            if e0.shape == e1.shape:
                worst = max(worst, rel_err(e0, e1)[0])
        cross = {"a": d0.name, "b": d1.name, "worst_rel": worst}
    rep = {"thresholds": {"stage_rel": STAGE_REL, "logit_top10": LOGIT_TOP10, "logit_all": LOGIT_ALL,
                          "selfcheck": SELFCHECK},
           "reference": {k: info[k] for k in ("torch", "transformers", "device", "attn_implementation", "dtype", "tf32",
                                               "reference_peak_mib", "selfcheck")},
           "prompt_tokens": P, "engine_generated": gen, "hf_greedy": hf, "greedy_equal": gen == hf,
           "first_token_difference": None if gen == hf else agree,
           "teacher_forced_min_top2_margin": float(margins.min()), "teacher_forced_min_margin_step": int(margins.argmin()),
           "hf_noise_floor_cached_vs_full": floor, "runs": runs, "engine_chunked_vs_full": cross,
           "pass": all(r["pass"] for r in runs) and all(c["pass"] for c in info["selfcheck"])}
    Path(a.report).write_text(json.dumps(rep, indent=2) + "\n", encoding="utf-8")
    for r in runs:
        lp, ld = r["prefill_logits"], r["decode_logits"]
        print(f"{r['dump']} (chunk {r['max_chunk']}): worst stage rel {r['worst_stage_rel']:.2e}; prefill logits top10 "
              f"{lp['max_abs_top10']:.2e} all {lp['max_abs_all']:.2e} argmax {lp['argmax_equal']}/{lp['rows']}"
              + (f"; decode logits top10 {ld['max_abs_top10']:.2e} all {ld['max_abs_all']:.2e} argmax "
                 f"{ld['argmax_equal']}/{ld['rows']}" if ld else "") + f"; {'PASS' if r['pass'] else 'FAIL'}")
    if floor:
        print(f"HF noise floor (cached vs full): top10 {floor['max_abs_top10']:.2e} all {floor['max_abs_all']:.2e}")
    if cross:
        print(f"engine {cross['a']} vs {cross['b']}: worst rel {cross['worst_rel']:.2e}")
    print(f"greedy equal to HF: {gen == hf}; min teacher forced top2 margin {margins.min():.3f} at step "
          f"{int(margins.argmin())}; overall {'PASS' if rep['pass'] else 'FAIL'}")
    return 0 if rep["pass"] else 1


def cmd_longctx(a) -> int:
    """Long prompt check without per stage rows: the teacher forced pass keeps only the generated rows' logits, so a
    prompt past the old 4096 limit fits beside the reference. Gates are the ones above (LOGIT_TOP10, LOGIT_ALL, every
    argmax equal, the engine greedy tokens equal to an independent HF greedy run with its cache) over the rows up to
    the first --stop token; rows after it (generated with --ignore-eos past the end of the answer) are reported apart."""
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")
    dev = torch.device("cuda")
    model_path = Path(a.model)
    config_path = Path(a.config) if a.config else model_path.parent / "config.json"
    prompt = read_ids(a.ids_file)
    runs = []
    if len(a.engine_json) != len(a.engine_logits):
        raise SystemExit("give one --engine-logits per --engine-json")
    for js, lf in zip(a.engine_json, a.engine_logits):
        meta = json.loads(Path(js).read_text(encoding="utf-8"))
        if meta["prompt_tokens"] != len(prompt):
            raise SystemExit(f"{js} was made from a different prompt")
        runs.append((Path(js).name, meta, np.fromfile(lf, dtype=np.float32)))
    gen = [int(t) for t in runs[0][1]["generated"]]
    if any([int(t) for t in m["generated"]] != gen for _, m, _ in runs):
        print("note: the engine runs disagree on tokens; rows are scored against the first run's sequence")
    t0 = time.perf_counter()
    model, rd, cfg = build_reference(model_path, config_path, dev, a.attn)
    print(f"reference built in {time.perf_counter() - t0:.1f} s ({a.attn} attention)")
    checks = selfcheck(rd, model, cfg)
    if not all(c["pass"] for c in checks):
        raise SystemExit("RefQLinear self check failed; the reference is not trusted")
    p, n = len(prompt), len(gen)
    seq = prompt + gen[:-1]
    t0 = time.perf_counter()
    tf = model(input_ids=torch.tensor([seq], device=dev), position_ids=torch.arange(len(seq), device=dev)[None],
               use_cache=False, logits_to_keep=n).logits[0].float().cpu().numpy()
    torch.cuda.synchronize()
    print(f"teacher forced pass over {len(seq)} tokens in {time.perf_counter() - t0:.1f} s")
    torch.cuda.empty_cache()
    from transformers import DynamicCache
    cache = DynamicCache(config=model.config)
    lg = model(input_ids=torch.tensor([prompt], device=dev), position_ids=torch.arange(p, device=dev)[None],
               past_key_values=cache, use_cache=True, logits_to_keep=1).logits[0, -1]
    hf_tok = [int(lg.argmax())]
    for k in range(n - 1):
        lg = model(input_ids=torch.tensor([[hf_tok[-1]]], device=dev), position_ids=torch.tensor([[p + k]], device=dev),
                   past_key_values=cache, use_cache=True, logits_to_keep=1).logits[0, -1]
        hf_tok.append(int(lg.argmax()))
    peak = torch.cuda.max_memory_allocated() / 2**20
    srt = np.sort(tf, axis=1)
    margins = srt[:, -1] - srt[:, -2]
    stops = {int(t) for t in a.stop.replace(",", " ").split()}
    rep = {"thresholds": {"logit_top10": LOGIT_TOP10, "logit_all": LOGIT_ALL}, "stop_ids": sorted(stops),
           "reference": {"torch": torch.__version__, "transformers": __import__("transformers").__version__,
                         "device": torch.cuda.get_device_name(0), "attn_implementation": a.attn, "dtype": "float32",
                         "tf32": False, "reference_peak_mib": round(peak, 1), "selfcheck": checks},
           "prompt_tokens": p, "engine_generated": gen, "hf_greedy": hf_tok, "greedy_equal": gen == hf_tok,
           "min_top2_margin": float(margins.min()), "runs": []}
    ok = True
    for name, meta, raw in runs:
        if raw.size != n * tf.shape[1]:
            raise SystemExit(f"{name}: {raw.size} logits, expected {n} rows of {tf.shape[1]}")
        # Rows up to the first stop token (the row that predicts it included) continue the prompt; rows after it read
        # tokens the model ended on (--ignore-eos) and are reported apart, outside the gate.
        e = raw.reshape(n, -1)
        k = next((i for i, t in enumerate(gen) if t in stops), n - 1) + 1
        s = logit_stats(e[:k], tf[:k])
        after = logit_stats(e[k:], tf[k:]) if k < n else None
        good = (s["max_abs_top10"] <= LOGIT_TOP10 and s["max_abs_all"] <= LOGIT_ALL and s["argmax_equal"] == s["rows"]
                and [int(t) for t in meta["generated"]][:k] == hf_tok[:k])
        ok = ok and good
        rep["runs"].append({"run": name, "kv_cache": meta.get("kv_cache"), "max_ctx": meta.get("max_ctx"),
                            "max_chunk": meta.get("max_chunk"), "prompt_tok_s": meta.get("prompt_tok_s"),
                            "decode_tok_s": meta.get("decode_tok_s"), "rows_to_stop": k, **s, "after_stop": after,
                            "greedy_equal_hf": [int(t) for t in meta["generated"]] == hf_tok, "pass": good})
        print(f"{name} (kv {meta.get('kv_cache')}): {k} rows to the stop: logits top10 {s['max_abs_top10']:.2e} all "
              f"{s['max_abs_all']:.2e} argmax {s['argmax_equal']}/{s['rows']}; {'PASS' if good else 'FAIL'}" + (
              f"; {n - k} rows after it (not gated): top10 {after['max_abs_top10']:.2e} all "
              f"{after['max_abs_all']:.2e} argmax {after['argmax_equal']}/{after['rows']}" if after else ""))
    rep["pass"] = ok
    Path(a.report).write_text(json.dumps(rep, indent=2) + "\n", encoding="utf-8")
    print(f"{p} prompt tokens; greedy equal to HF: {gen == hf_tok}; min top2 margin {margins.min():.3f}; reference "
          f"peak {peak:.0f} MiB; overall {'PASS' if ok else 'FAIL'}")
    return 0 if ok else 1


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("ids")
    s.add_argument("--model-dir", required=True)
    s.add_argument("--prompt", required=True)
    s.add_argument("--out", required=True)
    s = sub.add_parser("reference")
    s.add_argument("--model", required=True)
    s.add_argument("--config")
    s.add_argument("--ids-file", required=True)
    s.add_argument("--engine-dump", required=True)
    s.add_argument("--out", required=True)
    s = sub.add_parser("compare")
    s.add_argument("--ref", required=True)
    s.add_argument("--dump", action="append", required=True)
    s.add_argument("--report", required=True)
    s = sub.add_parser("longctx")
    s.add_argument("--model", required=True)
    s.add_argument("--config")
    s.add_argument("--ids-file", required=True)
    s.add_argument("--engine-json", action="append", required=True)
    s.add_argument("--engine-logits", action="append", required=True)
    s.add_argument("--attn", default="eager", choices=("eager", "sdpa"))
    s.add_argument("--stop", default="", help="stop token ids: rows after the first one are reported, not gated")
    s.add_argument("--report", required=True)
    a = ap.parse_args()
    return {"ids": cmd_ids, "reference": cmd_reference, "compare": cmd_compare, "longctx": cmd_longctx}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
