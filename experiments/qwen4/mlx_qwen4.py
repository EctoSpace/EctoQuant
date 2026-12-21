#!/usr/bin/env python3
"""MLX runner for the EctoQuant v3 Qwen4-35B-A3B file (text model).

Follows transformers 5.27 `modeling_qwen4_moe.py`. Reused from mlx-lm 0.32.2: the gated delta rule kernel
(`gated_delta_update`, `normalize_qk`), the expert matmul (`SwitchGLU` over 4-bit `gather_qmm`) and the KV cache.
New here: hyper-connections (4 residual streams), the hashed n-gram PLE layer (4-bit table read from the memory-mapped
file, only the rows a token needs), gated attention with partial RoPE, sigmoid-gated DeltaNet output norm.

Attention is dense. The model's sparse indexer keeps the top 2048 compressed key groups (8192 tokens at ratio 4),
so dense attention is exact up to that length; beyond it this runner differs from the reference.

  python3 -B experiments/qwen4/mlx_qwen4.py generate --prompt "The capital of France is" --max 32
  python3 -B experiments/qwen4/mlx_qwen4.py chat --prompt "Write a haiku about the sea."
  python3 -B experiments/qwen4/mlx_qwen4.py ppl --windows 32
  python3 -B experiments/qwen4/mlx_qwen4.py bench
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import numpy as np
from mlx.utils import tree_unflatten
from mlx_lm.models.cache import KVCache
from mlx_lm.models.gated_delta import gated_delta_update, normalize_qk
from mlx_lm.models.switch_layers import SwitchGLU

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ecq4_format as E  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
DEFAULT = ROOT / "models/qwen4-35b-a3b.ecqf"
import os
DT = {"bf16": mx.bfloat16, "f32": mx.float32}[os.environ.get("ECQ_DT", "bf16")]


class A:
    def __init__(self, d):
        self.__dict__.update(d)


def rms(x, eps, group=None):
    if group is None:
        return mx.fast.rms_norm(x, None, eps)
    s = x.shape
    return mx.fast.rms_norm(x.reshape(*s[:-1], -1, group), None, eps).reshape(s)


class Norm1p(nn.Module):
    """Qwen4 RMSNorm: x / rms(x) * (1 + w), in float32, optional per-group statistics."""

    def __init__(self, dim, eps, group=None):
        super().__init__()
        self.weight = mx.zeros((dim,))
        self.eps, self.group = eps, group

    def __call__(self, x):
        return rms(x.astype(mx.float32), self.eps, self.group) * (1.0 + self.weight.astype(mx.float32))


class HyperConnection(nn.Module):
    def __init__(self, a, combine=True):
        super().__init__()
        D = a.hidden_size * a.hc_count
        self.hc, self.H, self.combine = a.hc_count, a.hidden_size, combine
        self.hc_norm = Norm1p(D, a.rms_norm_eps, a.hidden_size)
        self.input_mix_weight_down = nn.Linear(D, a.hc_lowrank, bias=False)
        self.input_mix_weight_up = nn.Linear(a.hc_lowrank, D, bias=False)
        if combine:
            self.block_inject_weight = nn.Linear(D, a.hc_count, bias=False)

    def __call__(self, h):
        B, T, _ = h.shape
        hn = self.hc_norm(h)
        hb = hn.astype(DT)
        m = nn.silu(self.input_mix_weight_down(hb).astype(mx.float32) / self.hc)
        m = mx.sigmoid(self.input_mix_weight_up(m.astype(DT)).astype(mx.float32))
        mixed = (m.reshape(B, T, self.hc, self.H) * hn.reshape(B, T, self.hc, self.H)).mean(-2)
        if not self.combine:
            return mixed
        inj = 2 * mx.sigmoid(self.block_inject_weight(hb).astype(mx.float32) / self.hc)
        return mixed, inj


def inject(h, y, inj):
    B, T, _ = h.shape
    return h + (y.astype(mx.float32)[:, :, None, :] * inj[..., None]).reshape(B, T, -1)


class DeltaNet(nn.Module):
    def __init__(self, a):
        super().__init__()
        self.nk, self.nv = a.linear_num_key_heads, a.linear_num_value_heads
        self.dk, self.dv = a.linear_key_head_dim, a.linear_value_head_dim
        self.key_dim, self.value_dim = self.dk * self.nk, self.dv * self.nv
        self.K = a.linear_conv_kernel_dim
        self.conv_dim = 2 * self.key_dim + self.value_dim
        self.eps = a.rms_norm_eps
        self.conv1d = nn.Conv1d(self.conv_dim, self.conv_dim, self.K, groups=self.conv_dim, bias=False)
        self.in_proj_qkv = nn.Linear(a.hidden_size, self.conv_dim, bias=False)
        self.in_proj_z = nn.Linear(a.hidden_size, self.value_dim, bias=False)
        self.in_proj_b = nn.Linear(a.hidden_size, self.nv, bias=False)
        self.in_proj_a = nn.Linear(a.hidden_size, self.nv, bias=False)
        self.dt_bias = mx.ones((self.nv,))
        self.A_log = mx.zeros((self.nv,))
        self.norm = nn.Module()
        self.norm.weight = mx.ones((self.dv,))
        self.out_proj = nn.Linear(self.value_dim, a.hidden_size, bias=False)

    def __call__(self, x, cache):
        B, S, _ = x.shape
        qkv = self.in_proj_qkv(x)
        z = self.in_proj_z(x).reshape(B, S, self.nv, self.dv)
        b, a = self.in_proj_b(x), self.in_proj_a(x)
        st = cache.get("conv") if cache is not None else None
        if st is None:
            st = mx.zeros((B, self.K - 1, self.conv_dim), dtype=qkv.dtype)
        ci = mx.concatenate([st, qkv], axis=1)
        if cache is not None:
            cache["conv"] = ci[:, -(self.K - 1):, :]
        co = nn.silu(self.conv1d(ci))
        q, k, v = mx.split(co, [self.key_dim, 2 * self.key_dim], -1)
        q = q.reshape(B, S, self.nk, self.dk)
        k = k.reshape(B, S, self.nk, self.dk)
        v = v.reshape(B, S, self.nv, self.dv)
        q, k = normalize_qk(q, k, inv_scale=self.dk ** -0.5, eps=1e-6)
        state = cache.get("ssm") if cache is not None else None
        out, state = gated_delta_update(q, k, v, a, b, self.A_log, self.dt_bias, state, None)
        if cache is not None:
            cache["ssm"] = state
        out = mx.fast.rms_norm(out.astype(mx.float32), self.norm.weight.astype(mx.float32), self.eps)
        out = (out * mx.sigmoid(z.astype(mx.float32))).astype(DT)
        return self.out_proj(out.reshape(B, S, -1))


ROPE = {"pos3": None, "delta": 0}  # set by the image path; text-only runs leave it at None / 0
MROPE_SECTION = (11, 11, 10)


def mrope(x, rot, base, pos3):
    """Interleaved M-RoPE (transformers recomposition_frequencies): frequency j takes its position from axis
    1 (height) if j % 3 == 1 and j < 33, axis 2 (width) if j % 3 == 2 and j < 30, else axis 0 (time)."""
    nf = rot // 2
    axis = np.zeros(nf, dtype=np.int64)
    axis[1:MROPE_SECTION[1] * 3:3] = 1
    axis[2:MROPE_SECTION[2] * 3:3] = 2
    inv = base ** (-np.arange(0, rot, 2, dtype=np.float64) / rot)
    f = mx.array((pos3[axis, :].T.astype(np.float64) * inv[None, :]).astype(np.float32))  # (T, nf)
    cos = mx.concatenate([mx.cos(f), mx.cos(f)], -1).astype(x.dtype)
    sin = mx.concatenate([mx.sin(f), mx.sin(f)], -1).astype(x.dtype)
    r, rest = x[..., :rot], x[..., rot:]
    h = rot // 2
    rh = mx.concatenate([-r[..., h:], r[..., :h]], -1)
    return mx.concatenate([r * cos + rh * sin, rest], -1)


class Attention(nn.Module):
    def __init__(self, a):
        super().__init__()
        self.nh, self.nkv, self.hd = a.num_attention_heads, a.num_key_value_heads, a.head_dim
        self.rot = int(self.hd * a.partial_rotary_factor)
        self.base = a.rope_parameters["rope_theta"]
        self.q_proj = nn.Linear(a.hidden_size, self.nh * self.hd * 2, bias=False)
        self.k_proj = nn.Linear(a.hidden_size, self.nkv * self.hd, bias=False)
        self.v_proj = nn.Linear(a.hidden_size, self.nkv * self.hd, bias=False)
        self.o_proj = nn.Linear(self.nh * self.hd, a.hidden_size, bias=False)
        self.q_norm = Norm1p(self.hd, a.rms_norm_eps)
        self.k_norm = Norm1p(self.hd, a.rms_norm_eps)

    def __call__(self, x, cache):
        B, T, _ = x.shape
        qg = self.q_proj(x).reshape(B, T, self.nh, 2 * self.hd)
        q, gate = qg[..., : self.hd], qg[..., self.hd:]
        q = self.q_norm(q).astype(DT).transpose(0, 2, 1, 3)
        k = self.k_norm(self.k_proj(x).reshape(B, T, self.nkv, self.hd)).astype(DT).transpose(0, 2, 1, 3)
        v = self.v_proj(x).reshape(B, T, self.nkv, self.hd).transpose(0, 2, 1, 3)
        off = cache.offset if cache is not None else 0
        if ROPE["pos3"] is not None:  # image prompt: 3-axis (time, height, width) positions
            q, k = mrope(q, self.rot, self.base, ROPE["pos3"]), mrope(k, self.rot, self.base, ROPE["pos3"])
        else:  # text: 1-D positions; after an image, shifted by the M-RoPE delta
            q = mx.fast.rope(q, self.rot, traditional=False, base=self.base, scale=1.0, offset=off + ROPE["delta"])
            k = mx.fast.rope(k, self.rot, traditional=False, base=self.base, scale=1.0, offset=off + ROPE["delta"])
        if cache is not None:
            k, v = cache.update_and_fetch(k, v)
        o = mx.fast.scaled_dot_product_attention(q, k, v, scale=self.hd ** -0.5, mask="causal" if T > 1 else None)
        o = o.transpose(0, 2, 1, 3).reshape(B, T, -1)
        o = (o.astype(mx.float32) * mx.sigmoid(gate.reshape(B, T, -1).astype(mx.float32))).astype(DT)
        return self.o_proj(o)


class MLP(nn.Module):
    def __init__(self, d, h):
        super().__init__()
        self.gate_proj = nn.Linear(d, h, bias=False)
        self.up_proj = nn.Linear(d, h, bias=False)
        self.down_proj = nn.Linear(h, d, bias=False)

    def __call__(self, x):
        return self.down_proj(nn.silu(self.gate_proj(x)) * self.up_proj(x))


class MoE(nn.Module):
    def __init__(self, a):
        super().__init__()
        self.k = a.num_experts_per_tok
        self.gate = nn.Linear(a.hidden_size, a.num_experts, bias=False)
        self.switch_mlp = SwitchGLU(a.hidden_size, a.moe_intermediate_size, a.num_experts)
        self.shared_expert = MLP(a.hidden_size, a.shared_expert_intermediate_size)
        self.shared_expert_gate = nn.Linear(a.hidden_size, 1, bias=False)

    def __call__(self, x):
        g = mx.softmax(self.gate(x).astype(mx.float32), axis=-1, precise=True)
        inds = mx.stop_gradient(mx.argpartition(-g, kth=self.k - 1, axis=-1)[..., : self.k])  # no value change
        sc = mx.take_along_axis(g, inds, axis=-1)
        sc = sc / sc.sum(-1, keepdims=True)
        y = (self.switch_mlp(x, inds).astype(mx.float32) * sc[..., None]).sum(-2)
        sh = mx.sigmoid(self.shared_expert_gate(x).astype(mx.float32)) * self.shared_expert(x).astype(mx.float32)
        return (y + sh).astype(DT)


class NGramTable:
    """4-bit table rows gathered from the memory-mapped file and dequantized on the GPU."""

    def __init__(self, rd, name, group, bits, mult, sizes, offsets, eos, ngram_size, heads_per_ngram):
        self.q, self.s, self.b = rd.array(name + ".q"), rd.array(name + ".scales"), rd.array(name + ".biases")
        self.group, self.bits = group, bits
        self.mult, self.sizes, self.offsets = mult, sizes, offsets
        self.eos, self.n, self.hpn = eos, ngram_size, heads_per_ngram
        self.ctx = ngram_size - 1

    def shift(self, hist, s):
        T = hist.shape[1]
        if s == 0:
            return hist
        pos = np.arange(T)
        eos_pos = np.where(hist == self.eos, pos, -1)
        prev_incl = np.maximum.accumulate(eos_pos, axis=1)
        prev = np.concatenate([np.full((hist.shape[0], 1), -1), prev_incl[:, :-1]], axis=1)
        pis = pos[None] - (prev + 1)
        src = pos - s
        shifted = hist[:, np.clip(src, 0, None)]
        valid = (pis >= s) & (src[None] >= 0)
        return np.where(valid, shifted, self.eos)

    def ids(self, input_ids, prev_ctx):
        hist = np.concatenate([prev_ctx, input_ids], axis=1).astype(np.int64)
        sh = [self.shift(hist, s) for s in range(self.n)]
        blocks = []
        with np.errstate(over="ignore"):
            for ng in range(2, self.n + 1):
                a0 = (ng - 2) * self.hpn
                mixed = sh[0] * self.mult[0]
                for p in range(1, ng):
                    mixed = np.bitwise_xor(mixed, sh[p] * self.mult[p])
                blocks.append(np.remainder(mixed[..., None], self.sizes[a0:a0 + self.hpn]) + self.offsets[a0:a0 + self.hpn])
        out = np.concatenate(blocks, -1)[:, -input_ids.shape[1]:]
        return out, hist[:, -self.ctx:]

    def lookup(self, rows):
        flat = rows.reshape(-1)
        uniq, inv = np.unique(flat, return_inverse=True)
        q = mx.array(self.q[uniq])
        s = mx.array(self.s[uniq]).view(mx.bfloat16)
        b = mx.array(self.b[uniq]).view(mx.bfloat16)
        d = mx.dequantize(q, s, b, group_size=self.group, bits=self.bits)
        return d[mx.array(inv.astype(np.int32))].reshape(*rows.shape[:-1], -1)


class PLE(nn.Module):
    def __init__(self, a):
        super().__init__()
        D = a.hidden_size * a.hc_count
        self.hc, self.H = a.hc_count, a.hidden_size
        self.K, self.dil = a.ple_conv_kernel_size, a.ngram_size
        self.key_proj = nn.Linear(a.ple_embed_dim, D, bias=False)
        self.value_proj = nn.Linear(a.ple_embed_dim, a.hidden_size, bias=False)
        self.norm_key = Norm1p(D, a.rms_norm_eps, a.hidden_size)
        self.norm_query = Norm1p(D, a.rms_norm_eps, a.hidden_size)
        self.norm_conv = Norm1p(D, a.rms_norm_eps, a.hidden_size)
        self.conv1d = nn.Conv1d(D, D, self.K, groups=D, dilation=self.dil, bias=False)
        self.table: NGramTable | None = None

    def __call__(self, h, input_ids, cache):
        B, T, _ = h.shape
        prev = cache.get("ctx") if cache is not None else None
        if prev is None:
            prev = np.full((B, self.table.ctx), self.table.eos, np.int64)
        rows, ctx = self.table.ids(input_ids, prev)
        if cache is not None:
            cache["ctx"] = ctx
        emb = self.table.lookup(rows).astype(DT)
        key = self.norm_key(self.key_proj(emb)).reshape(B, T, self.hc, self.H)
        value = self.value_proj(emb).astype(mx.float32)
        query = self.norm_query(h).reshape(B, T, self.hc, self.H)
        g = (key * query).sum(-1, keepdims=True) / math.sqrt(self.H)
        g = mx.sqrt(mx.maximum(mx.abs(g), 1e-6)) * mx.sign(g)
        gv = (mx.sigmoid(g) * value[:, :, None, :]).reshape(B, T, -1)
        gvn = self.norm_conv(gv).astype(DT)
        L = (self.K - 1) * self.dil
        st = cache.get("conv") if cache is not None else None
        if st is None:
            st = mx.zeros((B, L, gvn.shape[-1]), dtype=gvn.dtype)
        ci = mx.concatenate([st, gvn], axis=1)
        if cache is not None:
            cache["conv"] = ci[:, -L:, :]
        conv = nn.silu(self.conv1d(ci).astype(mx.float32))
        return gv + conv


class Layer(nn.Module):
    def __init__(self, a, i):
        super().__init__()
        self.linear = a.layer_types[i] == "linear_attention"
        if self.linear:
            self.linear_attn = DeltaNet(a)
        else:
            self.self_attn = Attention(a)
        self.mlp = MoE(a)
        self.has_ple = (i + 1) in a.ple_layer_ids
        if self.has_ple:
            self.ple = PLE(a)
        self.attn_hyper_connection = HyperConnection(a)
        self.mlp_hyper_connection = HyperConnection(a)

    def __call__(self, h, ids, cache):
        if self.has_ple:
            h = h + self.ple(h, ids, cache["ple"] if cache is not None else None)
        x, inj = self.attn_hyper_connection(h)
        x = x.astype(DT)
        if self.linear:
            y = self.linear_attn(x, cache["mix"] if cache is not None else None)
        else:
            y = self.self_attn(x, cache["mix"] if cache is not None else None)
        h = inject(h, y, inj)
        x, inj = self.mlp_hyper_connection(h)
        h = inject(h, self.mlp(x.astype(DT)), inj)
        return h


class Model(nn.Module):
    def __init__(self, a):
        super().__init__()
        self.a = a
        self.embed_tokens = nn.Embedding(a.vocab_size, a.hidden_size)
        self.layers = [Layer(a, i) for i in range(a.num_hidden_layers)]
        self.hyper_connection_mixer = HyperConnection(a, combine=False)
        self.lm_head = nn.Linear(a.hidden_size, a.vocab_size, bias=False)

    def make_cache(self):
        out = []
        for l in self.layers:
            c = {"mix": {} if l.linear else KVCache()}
            if l.has_ple:
                c["ple"] = {}
            out.append(c)
        return out

    def streams(self, ids_np, cache=None, embeds=None):
        """The 4 hyper-connection streams after the last layer (what the MTP head reads)."""
        ids = mx.array(ids_np.astype(np.int32))
        h = (self.embed_tokens(ids) if embeds is None else embeds).astype(mx.float32)
        h = mx.tile(h, (1, 1, self.a.hc_count))
        for i, l in enumerate(self.layers):
            h = l(h, ids_np, cache[i] if cache is not None else None)
        return h

    def hidden(self, ids_np, cache=None, embeds=None):
        return self.hyper_connection_mixer(self.streams(ids_np, cache, embeds))

    def __call__(self, ids_np, cache=None):
        return self.lm_head(self.hidden(ids_np, cache).astype(DT))


def load(path=DEFAULT, verify=False):
    t0 = time.time()
    rd = E.Reader(path)
    if verify:
        bad = rd.verify()
        if bad:
            raise ValueError(f"{bad} tensors fail their SHA-256")
    man = rd.manifest
    a = A(man["config"])
    model = Model(a)
    qinfo = man["recipe"]["quantized"]
    body = {n: v for n, v in qinfo.items() if "ngram" not in n}
    g = {v["group"] for v in body.values()}
    bits = {v["bits"] for v in body.values()}
    assert len(g) == 1 and len(bits) == 1
    gs, bs = g.pop(), bits.pop()
    nn.quantize(model, group_size=gs, bits=bs, class_predicate=lambda p, m: p in body)
    weights = []
    for n, t in rd.tensors.items():
        if "ngram_embedding" in n or ".indexer." in n or n.endswith(("layer_multipliers", "ngram_heads_vocab_sizes", "ngram_heads_offsets")):
            continue
        arr = rd.array(n)
        if n.endswith(".q"):
            weights.append((n[:-2] + ".weight", mx.array(arr)))
            continue
        x = mx.array(arr)
        if t["dtype"] == "bf16":
            x = x.view(mx.bfloat16)
        if n.endswith("conv1d.weight"):
            x = x.transpose(0, 2, 1)
        if n.endswith((".scales", ".biases")):
            pass
        elif x.dtype == mx.bfloat16 and n.endswith(("A_log", "dt_bias")):
            x = x.astype(mx.float32)
        weights.append((n, x))
    model.load_weights(weights, strict=False)
    missing = [k for k, v in tree_flatten_params(model) if k not in dict(weights)]
    if missing:
        raise ValueError(f"weights missing from file: {missing[:5]} ... ({len(missing)})")
    for i, l in enumerate(model.layers):
        if l.has_ple:
            p = f"layers.{i}.ple.ple_embedding."
            ng = qinfo[p + "ngram_embedding"]
            l.ple.table = NGramTable(rd, p + "ngram_embedding", ng["group"], ng["bits"],
                                     rd.array(p + "layer_multipliers").astype(np.int64),
                                     rd.array(p + "ngram_heads_vocab_sizes").astype(np.int64),
                                     rd.array(p + "ngram_heads_offsets").astype(np.int64),
                                     a.eos_token_id if not isinstance(a.eos_token_id, list) else a.eos_token_id[0],
                                     a.ngram_size, a.heads_per_ngram)
    mx.eval(model.parameters())
    return model, rd, time.time() - t0


class PartsTable(NGramTable):
    """n-gram table stored as several quantized parts (mlx-community layout); rows are global ids."""

    def __init__(self, parts, group, bits, **kw):
        self.parts = parts
        self.starts = np.cumsum([0] + [p[0].shape[0] for p in parts])
        self.group, self.bits = group, bits
        for k, v in kw.items():
            setattr(self, k, v)
        self.ctx = self.n - 1

    def lookup(self, rows):
        flat = rows.reshape(-1)
        uniq, inv = np.unique(flat, return_inverse=True)
        part = np.searchsorted(self.starts, uniq, side="right") - 1
        outs = []
        for pi in np.unique(part):
            r = uniq[part == pi] - self.starts[pi]
            q, sc, bi = self.parts[pi]
            outs.append(mx.dequantize(mx.array(q[r]), mx.array(sc[r]).view(mx.bfloat16), mx.array(bi[r]).view(mx.bfloat16),
                                      group_size=self.group, bits=self.bits))
        d = mx.concatenate(outs, 0)
        return d[mx.array(inv.astype(np.int32))].reshape(*rows.shape[:-1], -1)


def load_mlx_dir(path):
    """Load an mlx-community style folder (model.safetensors.index.json, MLX affine quantization) into Model."""
    import struct
    t0 = time.time()
    path = Path(path)
    cfg = json.loads((path / "config.json").read_text())
    a = A(cfg["text_config"])
    gq = cfg["quantization"]
    wmap = json.loads((path / "model.safetensors.index.json").read_text())["weight_map"]
    hdrs = {}

    def get(k):
        f = wmap[k]
        if f not in hdrs:
            with open(path / f, "rb") as fh:
                n = struct.unpack("<Q", fh.read(8))[0]
                hdrs[f] = (8 + n, json.loads(fh.read(n)))
        base, h = hdrs[f]
        m = h[k]
        o0, o1 = m["data_offsets"]
        dt = {"BF16": np.uint16, "F32": np.float32, "U32": np.uint32, "I64": np.int64, "F16": np.float16}[m["dtype"]]
        return np.memmap(path / f, dtype=dt, mode="r", offset=base + o0, shape=tuple(m["shape"])), m["dtype"]

    model = Model(a)
    names = {k[len("model."):] if k.startswith("model.") else k: k for k in wmap
             if not k.startswith(("model.vision_tower", "mtp", "model.visual"))}
    qmods = {n[: -len(".scales")] for n in names if n.endswith(".scales") and "ngram_embedding" not in n}
    qmods |= {m.replace("input_mix_weight_down", "block_inject_weight") for m in qmods if m.endswith("input_mix_weight_down")
              and not m.startswith("hyper_connection_mixer")}
    import os
    restore = [r for r in os.environ.get("ECQ_RESTORE", "").split(",") if r]  # ablation: original BF16 for these
    rmods = {m for m in qmods if any(r in m for r in restore)}
    qmods -= rmods
    nn.quantize(model, group_size=gq["group_size"], bits=gq["bits"], class_predicate=lambda p_, m_: p_ in qmods)
    weights = []
    for n, k in names.items():
        if "ngram_embedding" in n or ".indexer." in n or n.endswith(("layer_multipliers", "ngram_heads_vocab_sizes", "ngram_heads_offsets")):
            continue
        arr, dt = get(k)
        x = mx.array(np.array(arr))
        if dt == "BF16":
            x = x.view(mx.bfloat16)
        if n.endswith("conv1d.weight") and x.shape[-1] != 1:
            x = x.transpose(0, 2, 1)
        if n.endswith(("hc_norm.weight", "q_norm.weight", "k_norm.weight", "norm_key.weight", "norm_query.weight",
                       "norm_conv.weight")):
            x = x.astype(mx.float32) - 1.0  # mlx-lm stores Qwen (1 + w) norms pre-shifted
        weights.append((n, x))
    # mlx-community fuses block_inject_weight (hc_count rows) into input_mix_weight_down (hc_lowrank rows): split back
    wd = dict(weights)
    for n in [n for n in wd if n.endswith("input_mix_weight_down.weight")]:
        base = n[: -len("input_mix_weight_down.weight")]
        if wd[n].shape[0] == a.hc_lowrank + a.hc_count and (base + "block_inject_weight.weight") not in wd:
            for t in ("weight", "scales", "biases"):
                full = wd[base + "input_mix_weight_down." + t]
                wd[base + "input_mix_weight_down." + t] = full[: a.hc_lowrank]
                wd[base + "block_inject_weight." + t] = full[a.hc_lowrank:]
    weights = list(wd.items())
    if rmods:
        rd0 = E.Reader(DEFAULT)
        for m in rmods:
            for t in ("weight", "scales", "biases"):
                wd.pop(f"{m}.{t}", None)
            wd[m + ".weight"] = mx.array(rd0.array(m + ".weight")).view(mx.bfloat16)
        print(json.dumps({"restored_bf16_modules": len(rmods), "patterns": restore}), flush=True)
    weights = list(wd.items())
    have = set(wd)
    missing = [k for k, _ in tree_flatten_params(model) if k not in have]
    if missing:
        raise ValueError(f"missing: {missing[:5]} ({len(missing)})")
    model.load_weights(weights, strict=False)
    for i, l in enumerate(model.layers):
        if l.has_ple:
            p_ = f"layers.{i}.ple.ple_embedding."
            idx = sorted({int(n.split("ngram_embedding.")[1].split(".")[0]) for n in names if n.startswith(p_ + "ngram_embedding.")})
            parts = [tuple(get(names[f"{p_}ngram_embedding.{j}.{t}"])[0] for t in ("weight", "scales", "biases")) for j in idx]
            buf = lambda t: np.array(get(names[p_ + t])[0]).astype(np.int64) if (p_ + t) in names else None
            mult, sizes, offs = buf("layer_multipliers"), buf("ngram_heads_vocab_sizes"), buf("ngram_heads_offsets")
            if mult is None:  # fixed hash constants of the model; take them from the EctoQuant file
                rd0 = E.Reader(DEFAULT)
                mult, sizes, offs = (rd0.array(p_ + t).astype(np.int64) for t in
                                     ("layer_multipliers", "ngram_heads_vocab_sizes", "ngram_heads_offsets"))
            l.ple.table = PartsTable(parts, gq["group_size"], gq["bits"], mult=mult, sizes=sizes, offsets=offs,
                                     eos=a.eos_token_id if not isinstance(a.eos_token_id, list) else a.eos_token_id[0],
                                     n=a.ngram_size, hpn=a.heads_per_ngram)
    mx.eval(model.parameters())
    return model, None, time.time() - t0


def tree_flatten_params(model):
    from mlx.utils import tree_flatten
    return [(k, v) for k, v in tree_flatten(model.parameters())]


def tokenizer(rd_path):
    from tokenizers import Tokenizer
    side = Path(str(rd_path)[: -len(".ecqf")] + ".sidecars")
    # Tokenizer, chat template and generation config must match the hashes pinned in the model before any is read.
    E.verify_sidecars(E.Reader(rd_path).manifest, side)
    return Tokenizer.from_file(str(side / "tokenizer.json")), side


# ---------------------------------------------------------------- sidecars: vision encoder and MTP head
IMAGE_PAD, VISION_START, VISION_END = 248056, 248053, 248054


def bf16_to_f32(u16):
    return (np.asarray(u16).astype(np.uint32) << 16).view(np.float32)


def load_vision(side):
    """Image encoder from vision.ecqf, run by transformers' reference Qwen3.5 vision model (the Qwen4 encoder is
    the same network: checked against transformers' Qwen4MoeVisionModel by check_vision.py). CPU, float32."""
    import torch
    from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5VisionConfig
    from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5VisionModel
    rd = E.Reader(side / "vision.ecqf")
    vc = dict(rd.manifest["config"]["vision_config"])
    vc.pop("model_type", None)
    vm = Qwen3_5VisionModel._from_config(Qwen3_5VisionConfig(**vc), dtype=torch.float32)
    sd = {n: torch.from_numpy(bf16_to_f32(rd.array(n)) if t["dtype"] == "bf16" else np.array(rd.array(n)))
          for n, t in rd.tensors.items()}
    missing, unexpected = vm.load_state_dict(sd, strict=False)
    missing = [m for m in missing if "inv_freq" not in m]
    if missing or unexpected:
        raise RuntimeError(f"vision weights do not match: missing {missing[:5]}, unexpected {unexpected[:5]}")
    return vm.eval()


def image_processor(side):
    from transformers import Qwen2VLImageProcessor
    cfg = json.loads((side / "preprocessor_config.json").read_text())
    return Qwen2VLImageProcessor(**{k: v for k, v in cfg.items() if k not in ("processor_class", "image_processor_type", "auto_map")})


def encode_image(vm, proc, path):
    import torch
    from PIL import Image
    inp = proc(images=[Image.open(path).convert("RGB")], return_tensors="pt")
    with torch.no_grad():
        out = vm(inp["pixel_values"].float(), grid_thw=inp["image_grid_thw"])
    feats = out.pooler_output if hasattr(out, "pooler_output") else out
    return feats.float().numpy(), [int(v) for v in inp["image_grid_thw"][0]]


def image_prompt(side, tok, question, n_img):
    import jinja2
    tpl = jinja2.Environment(extensions=["jinja2.ext.loopcontrols"]).from_string(template_text(side))
    msgs = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": question}]}]
    ids = tok.encode(tpl.render(messages=msgs, add_generation_prompt=True, enable_thinking=False), add_special_tokens=False).ids
    if ids.count(IMAGE_PAD) != 1:
        raise RuntimeError(f"chat template produced {ids.count(IMAGE_PAD)} image pads, expected 1")
    k = ids.index(IMAGE_PAD)
    return ids[:k] + [IMAGE_PAD] * n_img + ids[k + 1:]


def image_positions(ids, grid, merge=2):
    """(3, T) positions as transformers' get_rope_index: text counts up on all 3 axes; the image block holds
    (start, start + row, start + col) on the merged grid; text after it resumes at max + 1."""
    ids = np.array(ids)
    where = np.where(ids == IMAGE_PAD)[0]
    s, e = int(where[0]), int(where[-1]) + 1
    gh, gw = grid[1] // merge, grid[2] // merge
    assert e - s == grid[0] * gh * gw
    pre = np.arange(s)[None].repeat(3, 0)
    tt, hh, ww = np.meshgrid(np.arange(grid[0]), np.arange(gh), np.arange(gw), indexing="ij")
    img = np.stack([tt, hh, ww]).reshape(3, -1) + s
    nxt = int(img.max()) + 1
    post = (np.arange(len(ids) - e) + nxt)[None].repeat(3, 0)
    return np.concatenate([pre, img, post], 1)


def generate_image(model, tok, ids, feats, pos3, max_new, stop):
    emb = model.embed_tokens(mx.array(np.array([ids], np.int32)))
    where = mx.array(np.where(np.array(ids) == IMAGE_PAD)[0].astype(np.int32))
    emb = emb.at[0, where].add(mx.array(feats).astype(emb.dtype) - emb[0, where])
    cache = model.make_cache()
    t0 = time.time()
    ROPE["pos3"] = pos3
    try:
        logits = model.lm_head(model.hidden(np.array([ids]), cache, emb).astype(DT))
    finally:
        ROPE["pos3"] = None
    ROPE["delta"] = int(pos3.max()) + 1 - len(ids)
    out = [int(mx.argmax(logits[0, -1]).item())]
    t1 = time.time()
    try:
        while len(out) < max_new and out[-1] not in stop:
            out.append(int(mx.argmax(model(np.array([[out[-1]]]), cache)[0, -1]).item()))
    finally:
        ROPE["delta"] = 0
    return out, {"prompt_tokens": len(ids), "image_tokens": int(feats.shape[0]), "prefill_s": round(t1 - t0, 2),
                 "decode_tok_s": round((len(out) - 1) / max(time.time() - t1, 1e-9), 2)}


class MTPHead(nn.Module):
    """Qwen4 MTP head: fuse the next token's embedding with the 4 main-model streams, one full-attention MoE
    layer with hyper-connections, the head's own stream mixer, then the main lm_head."""

    def __init__(self, a):
        super().__init__()
        D, self.hc = a.hidden_size, a.hc_count
        self.pre_fc_norm_embedding = Norm1p(D, a.rms_norm_eps)
        self.pre_fc_norm_hidden = Norm1p(D * a.hc_count, a.rms_norm_eps)  # one RMS over all 4 streams
        self.fc_embedding = nn.Linear(D, D, bias=False)
        self.fc_hidden = nn.Linear(D, D, bias=False)
        la = A(dict(a.__dict__, layer_types=["full_attention"], ple_layer_ids=[]))
        self.layers = [Layer(la, 0)]
        self.hyper_connection_mixer = HyperConnection(a, combine=False)

    def __call__(self, emb, streams, cache):
        B, T, _ = streams.shape
        e = self.fc_embedding(self.pre_fc_norm_embedding(emb).astype(DT)).astype(mx.float32)
        hs = self.pre_fc_norm_hidden(streams).astype(DT).reshape(B, T, self.hc, -1)
        x = (e[:, :, None, :] + self.fc_hidden(hs).astype(mx.float32)).reshape(B, T, -1)
        x = self.layers[0](x, None, cache)
        return self.hyper_connection_mixer(x), x


def load_mtp(side, a):
    rd = E.Reader(side / "mtp.ecqf")
    head = MTPHead(a)
    q = rd.manifest["recipe"]["quantized"]
    nn.quantize(head, group_size=64, bits=4, class_predicate=lambda p, m: p in q)
    w = []
    for n, t in rd.tensors.items():
        if ".indexer." in n:
            continue
        x = mx.array(rd.array(n))
        if n.endswith(".q"):
            w.append((n[:-2] + ".weight", x))
            continue
        w.append((n, x.view(mx.bfloat16) if t["dtype"] == "bf16" else x))
    head.load_weights(w, strict=False)
    missing = [k for k, _ in tree_flatten_params(head) if k not in dict(w)]
    if missing:
        raise ValueError(f"MTP weights missing: {missing[:5]}")
    mx.eval(head.parameters())
    return head


def snapshot(cache):
    return [{k: (v.offset if isinstance(v, KVCache) else dict(v)) for k, v in c.items()} for c in cache]


def restore(cache, snap):
    for c, s in zip(cache, snap):
        for k, v in c.items():
            if isinstance(v, KVCache):
                v.trim(v.offset - s[k])
            else:
                v.clear()
                v.update(s[k])


def generate_mtp(model, head, ids, max_new, k, stop):
    """Greedy speculative decoding: the MTP head drafts k tokens, the main model checks them in one pass. Output is
    the main model's own greedy output; a rejected draft rolls the recurrent states back and re-feeds what was
    accepted."""
    cache, mc = model.make_cache(), [{"mix": KVCache()}][0]
    lm = lambda h: mx.argmax(model.lm_head(h.astype(DT)), -1)  # noqa: E731
    t0 = time.time()
    H = model.streams(np.array([ids]), cache)
    t = int(lm(model.hyper_connection_mixer(H[:, -1:]))[0, 0].item())
    lh, ph = head(model.embed_tokens(mx.array([ids[1:] + [t]])), H, mc)
    d, seed = int(lm(lh[:, -1:])[0, 0].item()), ph[:, -1:]
    t1 = time.time()
    out, drafted, accepted, passes = [t], 0, 0, 0
    while len(out) < max_new and out[-1] not in stop:
        drafts, h = [d], seed
        for _ in range(k - 1):
            lh, h = head(model.embed_tokens(mx.array([[drafts[-1]]])), h, mc)
            drafts.append(int(lm(lh)[0, 0].item()))
        snap = snapshot(cache)
        Hv = model.streams(np.array([[t] + drafts]), cache)
        pred = np.array(lm(model.hyper_connection_mixer(Hv))[0])
        passes += 1
        a = 0
        while a < k and int(pred[a]) == drafts[a]:
            a += 1
        drafted, accepted = drafted + k, accepted + a
        new = drafts[:a] + [int(pred[a])]
        if a < k:
            restore(cache, snap)
            Hv = model.streams(np.array([[t] + drafts[:a]]), cache)
        mc["mix"].trim(k - 1)
        lh, ph = head(model.embed_tokens(mx.array([new])), Hv[:, : a + 1], mc)
        d, seed = int(lm(lh[:, -1:])[0, 0].item()), ph[:, -1:]
        for x in new:
            out.append(x)
            if x in stop or len(out) >= max_new:
                break
        t = out[-1]
    t2 = time.time()
    return out, {"prompt_tokens": len(ids), "prefill_s": round(t1 - t0, 2), "new_tokens": len(out),
                 "decode_tok_s": round((len(out) - 1) / max(t2 - t1, 1e-9), 2), "drafts_per_pass": k,
                 "acceptance": round(accepted / max(drafted, 1), 3), "tokens_per_pass": round((len(out) - 1) / max(passes, 1), 2)}


# ---------------------------------------------------------------- commands
def generate(model, tok, ids, max_new, stop=(), stream=True):
    cache = model.make_cache()
    t0 = time.time()
    logits = model(np.array([ids]), cache)
    nxt = int(mx.argmax(logits[0, -1]).item())
    t1 = time.time()
    out = [nxt]
    if stream:
        print(tok.decode([nxt]), end="", flush=True)
    for _ in range(max_new - 1):
        if nxt in stop:
            break
        logits = model(np.array([[nxt]]), cache)
        nxt = int(mx.argmax(logits[0, -1]).item())
        out.append(nxt)
        if stream:
            print(tok.decode([out[-1]]), end="", flush=True)
    t2 = time.time()
    if stream:
        print()
    return out, {"prompt_tokens": len(ids), "ttft_s": round(t1 - t0, 3), "prefill_tok_s": round(len(ids) / (t1 - t0), 1),
                 "new_tokens": len(out), "decode_tok_s": round((len(out) - 1) / max(t2 - t1, 1e-9), 2)}


def template_text(side):
    """The chat template without transformers' {% generation %} markers (they only tag assistant spans for
    training masks and change nothing in the rendered text)."""
    t = (side / "chat_template.jinja").read_text()
    import re
    return re.sub(r"\{%-?\s*(end)?generation\s*-?%\}", "", t)


def chat_ids(side, tok, text, thinking=True):
    import jinja2
    tpl = jinja2.Environment(extensions=["jinja2.ext.loopcontrols"]).from_string(template_text(side))
    extra = {} if thinking else {"enable_thinking": False}
    s = tpl.render(messages=[{"role": "user", "content": text}], add_generation_prompt=True, **extra)
    return tok.encode(s, add_special_tokens=False).ids


def rel(path):
    """Path as written into result files: relative to the repo, so no home folder ends up in them."""
    try:
        return str(Path(path).resolve().relative_to(ROOT))
    except ValueError:
        return Path(path).name


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default=str(DEFAULT))
    sub = p.add_subparsers(dest="cmd", required=True)
    g = sub.add_parser("generate")
    g.add_argument("--prompt", default="The capital of France is")
    g.add_argument("--max", type=int, default=32)
    c = sub.add_parser("chat")
    c.add_argument("--prompt", required=True)
    c.add_argument("--max", type=int, default=1024)
    c.add_argument("--effort", choices=["on", "off"], default="on", help="off: answer directly, without the thinking section")
    pp = sub.add_parser("ppl")
    pp.add_argument("--windows", type=int, default=32)
    pp.add_argument("--seq", type=int, default=512)
    pp.add_argument("--out", default="")
    sub.add_parser("bench")
    im = sub.add_parser("image")
    im.add_argument("--image", required=True)
    im.add_argument("--question", default="Describe this image in one sentence.")
    im.add_argument("--max", type=int, default=256)
    isu = sub.add_parser("image-suite")
    isu.add_argument("--out", default=str(ROOT / "experiments/qwen4/results/vision_ask.json"))
    mt = sub.add_parser("mtp")
    mt.add_argument("--out", default=str(ROOT / "experiments/qwen4/results/mtp_bench.json"))
    mt.add_argument("--prompt", default="Write a short explanation of how a bicycle gear system works.")
    mt.add_argument("--max", type=int, default=256)
    mt.add_argument("--k", default="1,2,3")
    sub.add_parser("verify")
    a = p.parse_args()
    if a.cmd == "verify":
        rd = E.Reader(a.model)
        t0 = time.time()
        bad = rd.verify()
        print(json.dumps({"tensors": len(rd.tensors), "bad": bad, "seconds": round(time.time() - t0, 1)}))
        return
    if Path(a.model).is_dir():
        model, rd, load_s = load_mlx_dir(a.model)
        from tokenizers import Tokenizer
        side = Path(a.model)
        tok = Tokenizer.from_file(str(side / "tokenizer.json"))
    else:
        model, rd, load_s = load(a.model)
        tok, side = tokenizer(a.model)
    print(json.dumps({"load_s": round(load_s, 1), "peak_mem_GiB": round(mx.get_peak_memory() / 2 ** 30, 2)}), flush=True)
    eos = {248044, 248046}
    if a.cmd == "generate":
        ids = tok.encode(a.prompt, add_special_tokens=False).ids
        print(a.prompt, end="", flush=True)
        _, st = generate(model, tok, ids, a.max, stop=eos)
        print(json.dumps(st))
    elif a.cmd == "chat":
        _, st = generate(model, tok, chat_ids(side, tok, a.prompt, a.effort == "on"), a.max, stop=eos)
        print(json.dumps(st))
    elif a.cmd == "image":
        t0 = time.time()
        vm, proc = load_vision(side), image_processor(side)
        feats, grid = encode_image(vm, proc, a.image)
        enc_s = time.time() - t0
        del vm  # free the CPU encoder before the GPU decode
        import gc
        gc.collect()
        ids = image_prompt(side, tok, a.question, feats.shape[0])
        out, st = generate_image(model, tok, ids, feats, image_positions(ids, grid), a.max, eos)
        st.update({"grid": grid, "encode_s": round(enc_s, 1)})
        print(tok.decode([x for x in out if x not in eos]).strip())
        print(json.dumps(st))
    elif a.cmd == "image-suite":
        import check_vision as CV
        CV.make_images()
        tests = [("red_circle.png", "Describe this image in one sentence.", [["circle"], ["red"]]),
                 ("red_circle.png", "What shape is in this image, and what color is it? Answer in a few words.", [["circle"], ["red"]]),
                 ("count_squares.png", "How many blue squares are in the image? Reply with a number only.", [["5", "five"]]),
                 ("text_code.png", "What text is written in the image? Reply with the text only.", [["qx-4271"]])]
        vm, proc = load_vision(side), image_processor(side)
        enc = {}
        for f in sorted({t[0] for t in tests}):
            t0 = time.time()
            enc[f] = (*encode_image(vm, proc, CV.WORK / f), round(time.time() - t0, 1))
        del vm
        import gc
        gc.collect()
        rows = []
        for f, q, acc in tests:
            feats, grid, enc_s = enc[f]
            ids = image_prompt(side, tok, q, feats.shape[0])
            out, st = generate_image(model, tok, ids, feats, image_positions(ids, grid), 64, eos)
            ans = tok.decode([x for x in out if x not in eos]).strip()
            ok = all(any(w in ans.lower() for w in g) for g in acc)
            rows.append({"image": f, "question": q, "answer": ans, "pass": ok, "grid": grid, "encode_s": enc_s, **st})
            print(json.dumps(rows[-1]), flush=True)
        res = {"model": rel(a.model), "vision_sidecar": rel(side / "vision.ecqf"), "greedy": True, "thinking": False,
               "pass": sum(r["pass"] for r in rows), "n": len(rows), "rows": rows}
        Path(a.out).write_text(json.dumps(res, indent=1))
        print(json.dumps({"pass": res["pass"], "n": res["n"]}))
    elif a.cmd == "mtp":
        head = load_mtp(side, model.a)
        ids = chat_ids(side, tok, a.prompt)
        generate(model, tok, ids, 8, stream=False)  # warm-up
        ref, st = generate(model, tok, ids, a.max, stop=eos, stream=False)
        res = {"plain": st}
        print("plain", json.dumps(st), flush=True)
        for k in [int(x) for x in a.k.split(",")]:
            generate_mtp(model, head, ids, 8, k, eos)  # warm-up
            out, st = generate_mtp(model, head, ids, a.max, k, eos)
            n = min(len(out), len(ref))
            st["same_tokens_as_plain"] = next((i for i in range(n) if out[i] != ref[i]), n)
            st["speedup"] = round(st["decode_tok_s"] / res["plain"]["decode_tok_s"], 2)
            res[f"k{k}"] = st
            print(f"k={k}", json.dumps(st), flush=True)
        print(tok.decode([x for x in ref if x not in eos])[:400])
        res["peak_mem_GiB"] = round(mx.get_peak_memory() / 2 ** 30, 2)
        res["prompt"], res["max_new"] = a.prompt, a.max
        Path(a.out).write_text(json.dumps(res, indent=1))
        print(json.dumps(res))
    elif a.cmd == "ppl":
        from datasets import load_dataset
        ds = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")
        all_ids = tok.encode("\n\n".join(ds["text"]), add_special_tokens=False).ids
        n = len(all_ids) // a.seq if a.windows <= 0 else min(a.windows, len(all_ids) // a.seq)
        nll, t0 = [], time.time()
        ref_path = ROOT / ("experiments/qwen4/work/ref/final_hidden_f16.npy" if n <= 32 else
                           "experiments/qwen4/work/ref_full/final_hidden_f16.npy")
        ref_h = np.load(ref_path, mmap_mode="r") if ref_path.exists() else None
        W = (mx.array(E.Reader(DEFAULT).array("lm_head.weight")).view(mx.bfloat16).astype(mx.float32)
             if ref_h is not None else None)  # the reference head is always the original BF16 one
        kl = agree = 0.0
        for w in range(n):
            ids = np.array([all_ids[w * a.seq:(w + 1) * a.seq]])
            lg = model(ids).astype(mx.float32)[0, :-1]
            tgt = mx.array(ids[0, 1:].astype(np.int32))
            l = (mx.logsumexp(lg, -1) - mx.take_along_axis(lg, tgt[:, None], -1)[:, 0]).sum()
            nll.append(float(l.item()))
            if ref_h is not None and w < ref_h.shape[0]:
                lr = mx.array(np.array(ref_h[w, :-1], np.float32)) @ W.T
                lpr, lpq = lr - mx.logsumexp(lr, -1, keepdims=True), lg - mx.logsumexp(lg, -1, keepdims=True)
                kl += float((mx.exp(lpr) * (lpr - lpq)).sum().item())
                agree += float((mx.argmax(lr, -1) == mx.argmax(lg, -1)).sum().item())
        tokens = n * (a.seq - 1)
        res = {"windows": n, "seq": a.seq, "ppl": math.exp(sum(nll) / tokens), "mean_nll": sum(nll) / tokens,
               "kl_per_token": kl / tokens if ref_h is not None else None,
               "top1_agree": agree / tokens if ref_h is not None else None, "dtype": str(DT), "model": rel(a.model),
               "seconds": round(time.time() - t0, 1), "nll_per_window": nll}
        if a.out:
            Path(a.out).write_text(json.dumps(res, indent=1))
        print(json.dumps({k: v for k, v in res.items() if k != "nll_per_window"}))
    elif a.cmd == "bench":
        rng = np.random.default_rng(0)
        from datasets import load_dataset
        ds = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")
        text_ids = tok.encode("\n\n".join(ds["text"][:2000]), add_special_tokens=False).ids
        res = {}
        for n in (128, 512, 2048, 4096):
            ids = text_ids[:n]
            generate(model, tok, ids, 8, stream=False)  # warm up at this prompt length (kernel compile, buffers)
            _, st = generate(model, tok, ids, 128, stream=False)
            res[n] = st
            print(n, json.dumps(st), flush=True)
        res["peak_mem_GiB"] = round(mx.get_peak_memory() / 2 ** 30, 2)
        print(json.dumps(res))


if __name__ == "__main__":
    main()
