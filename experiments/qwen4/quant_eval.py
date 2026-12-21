#!/usr/bin/env python3
"""Fake-quantization study for Qwen4-35B-A3B on top of the layer-streamed FP32 reference (ref_stream.py).

Weights are quantized and immediately dequantized to FP32 (no packed file yet): this measures quality per bit
before a container format is written. Layers are processed in order; with GPTQ each layer's Hessians come from the
calibration activations produced by the already-quantized earlier layers (standard sequential GPTQ).

Quantized modules ("body"): routed experts (gate_up, down), shared expert (gate, up, down), DeltaNet in_proj_qkv,
in_proj_z, out_proj, attention q/k/v/o. Kept at BF16: router, shared-expert gate, DeltaNet a/b, indexer, norms,
hyper-connection weights, PLE projections, embeddings, lm_head, n-gram table (unless --ngram-bits).

Methods (asymmetric per-group scale + offset):
  rtn    round to nearest
  gptq   GPTQ (Frantar et al. 2022), static groups, no act-order, damp 0.01 of mean diagonal
  mlx    MLX-style affine RTN (scale and bias rounded to BF16), the format of mlx-community *-4bit files

Calibration: WikiText-2 TRAIN ("\\n\\n".join), first --calib windows of 512 tokens (never the test windows).
Evaluation: first 32 x 512 windows of WikiText-2 test, the same windows as work/ref/summary.json; reports PPL,
mean KL(ref || quant) per token and top-1 agreement against the reference logits.

  envs/qwen4/bin/python -B experiments/qwen4/quant_eval.py --method mlx --bits 4 --group 64 --name mlx4_g64
  envs/qwen4/bin/python -B experiments/qwen4/quant_eval.py --method gptq --bits 4 --group 64 --name gptq4_g64
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ref_stream as R  # noqa: E402

ROOT = R.ROOT
WORK = ROOT / "experiments/qwen4/work"
RES = ROOT / "experiments/qwen4/results"


# ---------------------------------------------------------------- quantizers (batched over a leading dim)
GRID = {"kind": "affine"}  # "affine": min-max grid, f16 scale + f16 offset; "zp": range forced to include 0


def qparams(w, bits, mlx=False):
    """w [..., rows, g] -> scale, zero (or bias) per row of the group."""
    maxq = 2 ** bits - 1
    lo, hi = w.amin(-1, keepdim=True), w.amax(-1, keepdim=True)
    if mlx:
        scale = ((hi - lo) / maxq).clamp_min(1e-8).to(torch.bfloat16).float()
        bias = lo.to(torch.bfloat16).float()
        return scale, bias
    if GRID["kind"] == "affine":
        scale = ((hi - lo) / maxq).clamp_min(1e-8).half().float()
        return scale, lo.half().float()
    lo, hi = lo.clamp_max(0), hi.clamp_min(0)
    scale = ((hi - lo) / maxq).clamp_min(1e-8)
    zero = torch.round(-lo / scale)
    return scale.half().float(), zero


def qdq(w, scale, zero, bits, mlx=False):
    maxq = 2 ** bits - 1
    if mlx or GRID["kind"] == "affine":
        q = torch.clamp(torch.round((w - zero) / scale), 0, maxq)
        return q * scale + zero
    q = torch.clamp(torch.round(w / scale) + zero, 0, maxq)
    return (q - zero) * scale


def rtn(W, bits, group, mlx=False):
    """W [..., rows, cols]"""
    shp = W.shape
    Wg = W.reshape(*shp[:-1], shp[-1] // group, group)
    s, z = qparams(Wg, bits, mlx)
    return qdq(Wg, s, z, bits, mlx).reshape(shp)


def gptq(W, H, bits, group, damp=0.01, block=128):
    """Batched GPTQ. W [E, rows, cols] (fp32), H [E, cols, cols]. Returns dequantized W."""
    W = W.clone()
    E, rows, cols = W.shape
    assert block % group == 0 and cols % group == 0
    H = H.clone()
    bad = ~torch.isfinite(H).flatten(1).all(-1)
    if bad.any():
        raise FloatingPointError(f"non-finite Hessian in {int(bad.sum())} of {E} (first {int(bad.nonzero()[0])}), "
                                 f"absmax W {W.abs().max().item():.3g}")
    diag = torch.diagonal(H, dim1=-2, dim2=-1)
    dead = diag == 0
    diag[dead] = 1
    W.masked_fill_(dead[:, None, :], 0)
    damp_v = damp * diag.mean(-1)
    diag += damp_v[:, None]
    L = torch.linalg.cholesky(H)
    Hinv = torch.cholesky_inverse(L)
    Hinv = torch.linalg.cholesky(Hinv, upper=True)
    Q = torch.zeros_like(W)
    scale = zero = None
    for b0 in range(0, cols, block):
        b1 = min(b0 + block, cols)
        W1 = W[:, :, b0:b1].clone()
        Q1 = torch.zeros_like(W1)
        Err = torch.zeros_like(W1)
        Hi = Hinv[:, b0:b1, b0:b1]
        for j in range(b1 - b0):
            c = b0 + j
            if c % group == 0:
                scale, zero = qparams(W1[:, :, j:j + group], bits)
            w = W1[:, :, j:j + 1]
            q = qdq(w, scale, zero, bits)
            Q1[:, :, j:j + 1] = q
            d = Hi[:, j, j][:, None, None]
            err = (w - q) / d
            W1[:, :, j:] -= err * Hi[:, j:j + 1, j:][:, :, :]
            Err[:, :, j:j + 1] = err
        Q[:, :, b0:b1] = Q1
        W[:, :, b1:] -= Err @ Hinv[:, b0:b1, b1:]
    return Q


# ---------------------------------------------------------------- Hessian capture
class Cap:
    on = False
    lin: dict = {}
    exp_in = None
    exp_mid = None


def lin_hook(name):
    def h(mod, args):
        if not Cap.on:
            return
        x = args[0].reshape(-1, args[0].shape[-1]).float()
        acc = Cap.lin.get(name)
        Cap.lin[name] = (x.T @ x) if acc is None else acc + x.T @ x
    return h


def experts_forward_cap(self, hidden_states, top_k_index, top_k_weights):
    final = torch.zeros_like(hidden_states)
    mask = F.one_hot(top_k_index, num_classes=self.num_experts + 1).permute(2, 1, 0)
    hit = torch.greater(mask.sum(dim=(-1, -2)), 0).nonzero()
    for e in hit:
        e = int(e[0])
        if e == self.num_experts:
            continue
        pos, tok = torch.where(mask[e])
        x = hidden_states[tok]
        gu = self.gate_up_proj[e]
        gate, up = F.linear(x, gu.float() if gu.dtype != torch.float32 else gu).chunk(2, dim=-1)
        mid = self.act_fn(gate) * up
        dp = self.down_proj[e]
        h = F.linear(mid, dp.float() if dp.dtype != torch.float32 else dp)
        if Cap.on:
            Cap.exp_in[e] += x.T @ x
            Cap.exp_mid[e] += mid.T @ mid
            Cap.exp_n[e] += x.shape[0]
        h = h * top_k_weights[tok, pos, None]
        final.index_add_(0, tok, h.to(final.dtype))
    return final


R.Q.Qwen4MoeTextExperts.forward = experts_forward_cap

BODY = ("linear_attn.in_proj_qkv", "linear_attn.in_proj_z", "linear_attn.out_proj", "self_attn.q_proj",
        "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj", "mlp.shared_expert.gate_proj",
        "mlp.shared_expert.up_proj", "mlp.shared_expert.down_proj")


def body_linears(layer):
    return {n: m for n, m in layer.named_modules() if isinstance(m, nn.Linear) and n in BODY}


# ---------------------------------------------------------------- data
def windows(split, n, seq=512):
    from datasets import load_dataset
    ds = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split=split)
    ids = R.tokenizer().encode("\n\n".join(ds["text"]), add_special_tokens=False).ids
    n = min(n, len(ids) // seq)
    return torch.tensor(ids[: n * seq]).view(n, seq)


def run_batches(layer, state, kws, batch):
    for bi, s in enumerate(range(0, state.shape[0], batch)):
        state[s:s + batch] = layer(state[s:s + batch], **kws[bi])


def quantize_layer(layer, a, use_h):
    log = {}
    lins = body_linears(layer)
    for n, m in lins.items():
        W = m.weight.data.float()
        if a.method == "gptq" and use_h:
            print("  gptq", n, "H absmax", Cap.lin[n].abs().max().item(), flush=True)
            m.weight.data = gptq(W[None], Cap.lin[n][None], a.bits, a.group)[0]
            if not torch.isfinite(m.weight.data).all():
                print("  NON-FINITE", n, flush=True)
        else:
            m.weight.data = rtn(W, a.bits, a.group, mlx=a.method == "mlx")
    ex = layer.mlp.experts
    gu, dp = ex.gate_up_proj.float(), ex.down_proj.float()
    if a.method == "gptq" and use_h:
        out_gu, out_dp = torch.empty_like(gu), torch.empty_like(dp)
        print("  experts H absmax", Cap.exp_in.abs().max().item(), Cap.exp_mid.abs().max().item(), flush=True)
        for e0 in range(0, gu.shape[0], a.chunk):
            sl = slice(e0, e0 + a.chunk)
            out_gu[sl] = gptq(gu[sl], Cap.exp_in[sl], a.bits, a.group)
            out_dp[sl] = gptq(dp[sl], Cap.exp_mid[sl], a.bits, a.group)
        few = Cap.exp_n < a.min_tokens
        out_gu[few] = rtn(gu[few], a.bits, a.group)
        out_dp[few] = rtn(dp[few], a.bits, a.group)
        for nm, t in (("gate_up", out_gu), ("down", out_dp)):
            badE = (~torch.isfinite(t).flatten(1).all(-1)).nonzero().flatten().tolist()
            if badE:
                print(f"  NON-FINITE {nm} experts {badE[:8]} tokens {[int(Cap.exp_n[e]) for e in badE[:8]]}", flush=True)
        gu, dp = out_gu, out_dp
        log["experts_rtn_fallback"] = int(few.sum())
        log["expert_tokens_min"] = int(Cap.exp_n.min())
        log["expert_tokens_median"] = int(Cap.exp_n.median())
    else:
        gu = rtn(gu, a.bits, a.group, mlx=a.method == "mlx")
        dp = rtn(dp, a.bits, a.group, mlx=a.method == "mlx")
    ex.gate_up_proj = nn.Parameter(gu, requires_grad=False)
    ex.down_proj = nn.Parameter(dp, requires_grad=False)
    return log


def quantize_ngram(layer, bits, group):
    """Replace the lazy n-gram rows with RTN-dequantized rows (quantized on gather; same result as a stored table)."""
    lazy = layer.ple.ple_embedding.ngram_embedding
    orig = lazy.forward

    def fwd(ids):
        rows = orig(ids)
        return rtn(rows, bits, group)
    lazy.forward = fwd


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--method", choices=["rtn", "gptq", "mlx"], required=True)
    p.add_argument("--bits", type=int, default=4)
    p.add_argument("--group", type=int, default=64)
    p.add_argument("--ngram-bits", type=int, default=0, help="0 keeps the n-gram table at BF16")
    p.add_argument("--ngram-group", type=int, default=128)
    p.add_argument("--calib", type=int, default=64)
    p.add_argument("--eval", type=int, default=32)
    p.add_argument("--batch", type=int, default=4)
    p.add_argument("--chunk", type=int, default=32, help="experts per batched GPTQ call")
    p.add_argument("--grid", choices=["affine", "zp"], default="affine", help="grid for rtn and gptq")
    p.add_argument("--min-tokens", type=int, default=16, help="experts with fewer calibration tokens use RTN")
    p.add_argument("--layers", type=int, default=0, help="debug: stop after this many layers")
    p.add_argument("--name", required=True)
    a = p.parse_args()
    GRID["kind"] = a.grid
    RES.mkdir(parents=True, exist_ok=True)
    cfg = R.text_config()
    use_h = a.method == "gptq"
    rot, mixer = R.build_misc(cfg)

    def prep(ids):
        st, kws = [], []
        for s in range(0, ids.shape[0], a.batch):
            h, kw = R.prepare(cfg, ids[s:s + a.batch], rot)
            st.append(h)
            kws.append(kw)
        return torch.cat(st), kws

    ev_ids = windows("test", a.eval)
    ev, ev_kw = prep(ev_ids)
    if use_h:
        ca_ids = windows("train", a.calib)
        ca, ca_kw = prep(ca_ids)
    t_all = time.time()
    nl = a.layers or cfg.num_hidden_layers
    per_layer = []
    for i in range(nl):
        t0 = time.time()
        layer = R.build_layer(cfg, i)
        if a.ngram_bits and layer.ple is not None:
            quantize_ngram(layer, a.ngram_bits, a.ngram_group)
        if use_h:
            hooks = [m.register_forward_pre_hook(lin_hook(n)) for n, m in body_linears(layer).items()]
            E, D, M = cfg.num_experts, cfg.hidden_size, cfg.moe_intermediate_size
            Cap.lin = {}
            Cap.exp_in, Cap.exp_mid = torch.zeros(E, D, D), torch.zeros(E, M, M)
            Cap.exp_n = torch.zeros(E, dtype=torch.long)
            Cap.on = True
            for bi, s in enumerate(range(0, ca.shape[0], a.batch)):
                layer(ca[s:s + a.batch], **ca_kw[bi])
            Cap.on = False
            for h in hooks:
                h.remove()
        t1 = time.time()
        log = quantize_layer(layer, a, use_h)
        t2 = time.time()
        if use_h:
            Cap.exp_in = Cap.exp_mid = None
            Cap.lin = {}
            run_batches(layer, ca, ca_kw, a.batch)
        run_batches(layer, ev, ev_kw, a.batch)
        del layer
        log.update(layer=i, calib_s=round(t1 - t0, 1), quant_s=round(t2 - t1, 1), total_s=round(time.time() - t0, 1))
        per_layer.append(log)
        print(json.dumps(log), flush=True)
    if nl < cfg.num_hidden_layers:
        print("debug run, no evaluation")
        return
    ref_h = np.load(WORK / "ref/final_hidden_f16.npy", mmap_mode="r")
    nll = kl = agree = 0.0
    ntok = 0
    for s in range(0, ev.shape[0], a.batch):
        h = mixer(ev[s:s + a.batch])
        for j in range(h.shape[0]):
            lq = R.logits_of(h[j, :-1])
            lr = R.logits_of(torch.from_numpy(np.array(ref_h[s + j, :-1], dtype=np.float32)))
            tgt = ev_ids[s + j, 1:]
            nll += F.cross_entropy(lq, tgt, reduction="sum").item()
            lpq, lpr = F.log_softmax(lq, -1), F.log_softmax(lr, -1)
            kl += (lpr.exp() * (lpr - lpq)).sum().item()
            agree += (lq.argmax(-1) == lr.argmax(-1)).sum().item()
            ntok += tgt.numel()
    ref = json.loads((WORK / "ref/summary.json").read_text())
    out = {"name": a.name, "method": a.method, "bits": a.bits, "group": a.group, "grid": "mlx_bf16" if a.method == "mlx" else a.grid, "ngram_bits": a.ngram_bits,
           "ngram_group": a.ngram_group if a.ngram_bits else None, "calib_windows": a.calib if use_h else 0,
           "eval_windows": a.eval, "tokens": ntok, "ppl": math.exp(nll / ntok), "ref_ppl": ref["ppl"],
           "ppl_ratio": math.exp(nll / ntok) / ref["ppl"], "kl_per_token": kl / ntok, "top1_agree": agree / ntok,
           "seconds": round(time.time() - t_all, 1), "per_layer": per_layer}
    (RES / f"{a.name}.json").write_text(json.dumps(out, indent=1))
    print(json.dumps({k: v for k, v in out.items() if k != "per_layer"}))


if __name__ == "__main__":
    main()
