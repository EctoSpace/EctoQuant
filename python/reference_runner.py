#!/usr/bin/env python3
"""EctoQuant reference runner (MLX on Apple Silicon): loads an `.ecqf` (or `.hsos3`) + optional `.ecpl`,
runs a prompt, and logs peak RAM, tok/s and the top-10 next-token logits at every generated step.

The packed 3/4-bit words, f16 scales and f16 zeros are handed to `mx.quantized_matmul` unchanged (same
little-endian bitstream as spec section 5.1; zeros are MLX's affine biases). The input rotation is the
spec's Rademacher sign flip + blockwise Sylvester Hadamard (`mx.hadamard_transform`) + Butterfly plate.

Architecture: Qwen3.5 hybrid text model (48 Gated DeltaNet layers, 16 gated full-attention layers,
zero-centered RMSNorm, partial RoPE on 64 of 256 head dims, SwiGLU MLP).

  python3 -B python/reference_runner.py --model models/qwen3.8-27b-v2.ecqf --prompt "..." --max-new-tokens 64
  python3 -B python/reference_runner.py --model models/qwen3.8-27b-v2.ecqf --ids-file ids.txt --score-json out.json
"""

from __future__ import annotations

import argparse
import json
import math
import resource
import sys
import time
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
import ecqformat as ef  # noqa: E402

try:
    import mlx.core as mx
except ImportError:  # pragma: no cover
    print("reference_runner.py needs MLX (pip install mlx) on Apple Silicon")
    raise

NP_DT = {"u32": "<u4", "i32": "<i4", "f16": "<f2", "bf16": "<u2", "f32": "<f4", "i8": "i1", "u8": "u1"}
EOS_DEFAULT = (248046, 248044)
# Files transformers reads for the tokenizer and chat template; all must match the model's pinned hashes.
REF_SIDECARS = ("tokenizer.json", "tokenizer_config.json", "chat_template.jinja")


# =============================================================================================
# Weight sources
# =============================================================================================


class FileWeights:
    """Reads tensors and module descriptors from an .ecqf/.hsos3 via np.memmap (copied once into MLX)."""

    def __init__(self, path: Path, ecpl: Path | list | None = None) -> None:
        """ecpl: one cartridge, or a list applied in order (the second rotates the output of the first)."""
        self.bm = ef.open_base(path)
        self.manifest = self.bm.manifest
        self.tc = self.manifest["text_config"]
        self.mm = np.memmap(path, dtype=np.uint8, mode="r")
        self.deltas: dict[str, list[np.ndarray]] = {}
        files = [] if ecpl is None else list(ecpl) if isinstance(ecpl, (list, tuple)) else [ecpl]
        for f in files:
            e = ef.read_ecpl(Path(f).read_bytes())
            if e["fingerprint"] != self.bm.fingerprint:
                raise ValueError("cartridge base fingerprint does not match the model")
            for p in e["plates"]:
                q = np.frombuffer(p.q, dtype=np.int8).astype(np.float32) * p.scale
                self.deltas.setdefault(p.name, []).append(q.reshape(len(p.strides), p.half_dim))

    @property
    def delta(self) -> dict[str, np.ndarray]:
        """The single cartridge's angle changes per module (one cartridge loaded)."""
        return {k: v[0] for k, v in self.deltas.items() if len(v) == 1}

    def raw(self, name: str) -> np.ndarray:
        t = self.manifest["tensors"][name]
        return self.mm[t["offset"]:t["offset"] + t["nbytes"]].view(NP_DT[t["dtype"]]).reshape(t["shape"])

    def f32(self, name: str) -> np.ndarray:
        t = self.manifest["tensors"][name]
        a = np.asarray(self.raw(name))
        return (a.astype(np.uint32) << 16).view(np.float32) if t["dtype"] == "bf16" else a.astype(np.float32)

    def dense(self, name: str) -> mx.array:
        return mx.array(self.f32(name))

    def embed(self, ids: list[int]) -> mx.array:
        d = self.manifest["modules"]["model.embed_tokens"]
        q = self.raw(d["weight_q"])
        s = self.f32(d["weight_scale"])
        idx = np.asarray(ids)
        return mx.array(q[idx].astype(np.float32) * s[idx])

    def linear(self, name: str):
        d = self.manifest["modules"][name]
        th, strides = None, None
        if d.get("phase_theta"):
            base = self.f32(d["phase_theta"])
            stack = self.deltas.get(name, [])
            if len(stack) <= 1:
                th = base + stack[0] if stack else base
            else:  # R_n(...R_1(x)): undo the base stages between cartridges (as native/ does)
                parts, strides = [], []
                for k, dl in enumerate(stack):
                    if k and np.any(base):
                        parts.append(-base[::-1])
                        strides += list(d["phase_strides"])[::-1]
                    parts.append(base + dl)
                    strides += list(d["phase_strides"])
                th = np.concatenate(parts, axis=0)
            if not np.any(th):
                th, strides = None, None
        return QLinear(d, mx.array(np.asarray(self.raw(d["qweight"]))), self.dense(d["scales"]), self.dense(d["zeros"]),
                       mx.array(self.signs(d["in"], d["rademacher_seed"])), None if th is None else mx.array(th), strides)

    def signs(self, dim: int, seed: int) -> np.ndarray:
        bits = np.unpackbits(np.asarray(self.raw(f"rademacher.{dim}.{seed}")), bitorder="little")[:dim]
        return np.where(bits == 1, -1.0, 1.0).astype(np.float32)


class DenseWeights:
    """Plain float32 weights keyed by Hugging Face parameter names (architecture checks)."""

    def __init__(self, state: dict[str, np.ndarray], text_config: dict) -> None:
        self.state = state
        self.tc = text_config

    def dense(self, name: str) -> mx.array:
        return mx.array(self.state[name].astype(np.float32))

    def embed(self, ids: list[int]) -> mx.array:
        return mx.array(self.state["model.embed_tokens.weight"][np.asarray(ids)].astype(np.float32))

    def linear(self, name: str):
        w = mx.array(self.state[name + ".weight"].astype(np.float32))
        return lambda x: x @ w.T


class QLinear:
    def __init__(self, d: dict, qw, scales, zeros, signs, theta, strides: list | None = None) -> None:
        self.d, self.qw, self.scales, self.zeros, self.signs, self.theta = d, qw, scales, zeros, signs, theta
        self.B = d["block_size"]
        self.strides = strides or d["phase_strides"]

    def rotate(self, x: mx.array) -> mx.array:
        sh = x.shape
        xr = mx.hadamard_transform((x * self.signs).reshape(*sh[:-1], sh[-1] // self.B, self.B)).reshape(sh)
        if self.theta is not None:
            xr = butterfly(xr, self.theta, self.strides)
        return xr

    def __call__(self, x: mx.array) -> mx.array:
        return mx.quantized_matmul(self.rotate(x), self.qw, self.scales, self.zeros, transpose=True,
                                   group_size=self.d["group_size"], bits=self.d["bits"])


def butterfly(x: mx.array, theta: mx.array, strides: list[int]) -> mx.array:
    d = x.shape[-1]
    lead = x.shape[:-1]
    for k, t in enumerate(strides):
        v = x.reshape(*lead, d // (2 * t), 2, t)
        a, b = v[..., 0, :], v[..., 1, :]
        th = theta[k].reshape(d // (2 * t), t)
        c, s = mx.cos(th), mx.sin(th)
        x = mx.stack([c * a - s * b, s * a + c * b], axis=-2).reshape(*lead, d)
    return x


# =============================================================================================
# Model
# =============================================================================================


def rms1p(x: mx.array, w: mx.array, eps: float) -> mx.array:
    """Zero-centered RMSNorm: x / rms(x) * (1 + w)."""
    return x * mx.rsqrt(mx.mean(x * x, axis=-1, keepdims=True) + eps) * (1.0 + w)


def silu(x: mx.array) -> mx.array:
    return x * mx.sigmoid(x)


def softplus(x: mx.array) -> mx.array:
    return mx.logaddexp(x, mx.zeros_like(x))


class Cache:
    def __init__(self, model: "Model") -> None:
        tc = model.tc
        self.pos = 0
        self.conv: dict[int, mx.array] = {}
        self.state: dict[int, mx.array] = {}
        self.k: dict[int, mx.array | None] = {}
        self.v: dict[int, mx.array | None] = {}
        for i, lt in enumerate(tc["layer_types"]):
            if lt == "linear_attention":
                self.conv[i] = mx.zeros((tc["linear_conv_kernel_dim"] - 1, model.conv_dim))
                self.state[i] = mx.zeros((tc["linear_num_value_heads"], tc["linear_key_head_dim"], tc["linear_value_head_dim"]))
            else:
                self.k[i] = None
                self.v[i] = None


class Model:
    def __init__(self, w, text_config: dict | None = None, rope_theta: float = 1e7, partial_rotary: float = 0.25) -> None:
        self.w = w
        tc = self.tc = dict(text_config or w.tc)
        self.L = tc["num_hidden_layers"]
        self.eps = tc["rms_norm_eps"]
        self.hd = tc["head_dim"]
        self.nh, self.nkv = tc["num_attention_heads"], tc["num_key_value_heads"]
        self.lk, self.lv = tc["linear_num_key_heads"], tc["linear_num_value_heads"]
        self.dk, self.dv = tc["linear_key_head_dim"], tc["linear_value_head_dim"]
        self.conv_dim = 2 * self.lk * self.dk + self.lv * self.dv
        self.rot = int(self.hd * partial_rotary)
        self.inv_freq = mx.array(1.0 / (rope_theta ** (np.arange(0, self.rot, 2, dtype=np.float32) / self.rot)))
        self.layers = []
        for i, lt in enumerate(tc["layer_types"]):
            p = f"model.layers.{i}."
            L = {"type": lt, "in_ln": w.dense(p + "input_layernorm.weight"), "post_ln": w.dense(p + "post_attention_layernorm.weight"),
                 "gate": w.linear(p + "mlp.gate_proj"), "up": w.linear(p + "mlp.up_proj"), "down": w.linear(p + "mlp.down_proj")}
            if lt == "linear_attention":
                a = p + "linear_attn."
                L.update(qkv=w.linear(a + "in_proj_qkv"), z=w.linear(a + "in_proj_z"), out=w.linear(a + "out_proj"),
                         wa=w.dense(a + "in_proj_a.weight"), wb=w.dense(a + "in_proj_b.weight"),
                         A=-mx.exp(w.dense(a + "A_log")), dt_bias=w.dense(a + "dt_bias"),
                         conv=w.dense(a + "conv1d.weight").reshape(self.conv_dim, -1), norm=w.dense(a + "norm.weight"))
            else:
                a = p + "self_attn."
                L.update(q=w.linear(a + "q_proj"), k=w.linear(a + "k_proj"), v=w.linear(a + "v_proj"), o=w.linear(a + "o_proj"),
                         q_norm=w.dense(a + "q_norm.weight"), k_norm=w.dense(a + "k_norm.weight"))
            self.layers.append(L)
            mx.eval(*[v for v in L.values() if isinstance(v, mx.array)])
        self.norm = w.dense("model.norm.weight")
        self.lm_head = w.linear("lm_head")

    # ---- token mixers -----------------------------------------------------------------------
    def deltanet(self, L: dict, x: mx.array, i: int, c: Cache) -> mx.array:
        T = x.shape[0]
        qkv = L["qkv"](x)
        z = L["z"](x).reshape(T, self.lv, self.dv)
        beta = mx.sigmoid(x @ L["wb"].T)
        g = L["A"] * softplus(x @ L["wa"].T + L["dt_bias"])
        K = L["conv"].shape[1]
        seq = mx.concatenate([c.conv[i], qkv], axis=0)
        conv = sum(L["conv"][:, j] * seq[j:j + T] for j in range(K))
        c.conv[i] = seq[-(K - 1):]
        conv = silu(conv)
        kd = self.lk * self.dk
        q = conv[:, :kd].reshape(T, self.lk, self.dk)
        k = conv[:, kd:2 * kd].reshape(T, self.lk, self.dk)
        v = conv[:, 2 * kd:].reshape(T, self.lv, self.dv)
        q = q * mx.rsqrt(mx.sum(q * q, axis=-1, keepdims=True) + 1e-6) * (self.dk ** -0.5)
        k = k * mx.rsqrt(mx.sum(k * k, axis=-1, keepdims=True) + 1e-6)
        rep = self.lv // self.lk
        q, k = mx.repeat(q, rep, axis=1), mx.repeat(k, rep, axis=1)
        S = c.state[i]
        outs = []
        for t in range(T):
            S = S * mx.exp(g[t])[:, None, None]
            kv = mx.sum(S * k[t][:, :, None], axis=1)
            delta = (v[t] - kv) * beta[t][:, None]
            S = S + k[t][:, :, None] * delta[:, None, :]
            outs.append(mx.sum(S * q[t][:, :, None], axis=1))
        c.state[i] = S
        o = mx.stack(outs)  # [T, lv, dv]
        o = o * mx.rsqrt(mx.mean(o * o, axis=-1, keepdims=True) + self.eps) * L["norm"] * silu(z)
        return L["out"](o.reshape(T, -1))

    def rope(self, x: mx.array, pos0: int) -> mx.array:
        T = x.shape[0]
        f = mx.arange(pos0, pos0 + T, dtype=mx.float32)[:, None] * self.inv_freq[None, :]
        cos = mx.concatenate([mx.cos(f), mx.cos(f)], axis=-1)[:, None, :]
        sin = mx.concatenate([mx.sin(f), mx.sin(f)], axis=-1)[:, None, :]
        r, p = x[..., :self.rot], x[..., self.rot:]
        h = self.rot // 2
        rh = mx.concatenate([-r[..., h:], r[..., :h]], axis=-1)
        return mx.concatenate([r * cos + rh * sin, p], axis=-1)

    def attention(self, L: dict, x: mx.array, i: int, c: Cache) -> mx.array:
        T = x.shape[0]
        qg = L["q"](x).reshape(T, self.nh, 2 * self.hd)
        q, gate = qg[..., :self.hd], qg[..., self.hd:].reshape(T, -1)
        q = rms1p(q, L["q_norm"], self.eps)
        k = rms1p(L["k"](x).reshape(T, self.nkv, self.hd), L["k_norm"], self.eps)
        v = L["v"](x).reshape(T, self.nkv, self.hd)
        q, k = self.rope(q, c.pos), self.rope(k, c.pos)
        c.k[i] = k if c.k[i] is None else mx.concatenate([c.k[i], k], axis=0)
        c.v[i] = v if c.v[i] is None else mx.concatenate([c.v[i], v], axis=0)
        K, V = c.k[i], c.v[i]
        P = K.shape[0]
        rep = self.nh // self.nkv
        Kr, Vr = mx.repeat(K, rep, axis=1), mx.repeat(V, rep, axis=1)  # [P, nh, hd]
        s = mx.einsum("thd,phd->htp", q, Kr) * (self.hd ** -0.5)
        qpos = mx.arange(c.pos, c.pos + T)[:, None]
        kpos = mx.arange(P)[None, :]
        s = mx.where(kpos <= qpos, s, -mx.inf)
        p = mx.softmax(s, axis=-1)
        o = mx.einsum("htp,phd->thd", p, Vr).reshape(T, -1)
        return L["o"](o * mx.sigmoid(gate))

    def forward(self, ids: list[int], c: Cache, all_logits: bool = False) -> mx.array:
        h = self.w.embed(ids)
        for i, L in enumerate(self.layers):
            xn = rms1p(h, L["in_ln"], self.eps)
            h = h + (self.deltanet(L, xn, i, c) if L["type"] == "linear_attention" else self.attention(L, xn, i, c))
            xn = rms1p(h, L["post_ln"], self.eps)
            h = h + L["down"](silu(L["gate"](xn)) * L["up"](xn))
            mx.eval(h)
        c.pos += len(ids)
        hn = rms1p(h if all_logits else h[-1:], self.norm, self.eps)
        return self.lm_head(hn)


# =============================================================================================
# CLI
# =============================================================================================


def topk(logits: np.ndarray, k: int = 10) -> list[list[float]]:
    idx = np.argpartition(-logits, k)[:k]
    idx = idx[np.argsort(-logits[idx])]
    return [[int(j), float(logits[j])] for j in idx]


def peak_rss_gib() -> float:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**30  # bytes on macOS


def chat_ids(model_dir: Path, prompt: str) -> list[int]:
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(str(model_dir), local_files_only=True)
    text = tok.apply_chat_template([{"role": "user", "content": prompt}], tokenize=False, add_generation_prompt=True,
                                   enable_thinking=False)
    return tok(text, add_special_tokens=False)["input_ids"]


def decode(model_dir: Path, ids: list[int]) -> str:
    from tokenizers import Tokenizer

    return Tokenizer.from_file(str(model_dir / "tokenizer.json")).decode(ids, skip_special_tokens=False)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", type=Path, required=True)
    ap.add_argument("--ecpl", type=Path, action="append", help="a cartridge; repeat to stack them in order")
    ap.add_argument("--tokenizer-dir", type=Path, default=Path(__file__).resolve().parents[1] / "sidecars/qwen3.8-27b",
                    help="sidecar folder (checked against the model's pinned provenance.sidecar_sha256)")
    ap.add_argument("--prompt", help="user message (rendered with the chat template, thinking disabled)")
    ap.add_argument("--ids-file", type=Path, help="whitespace/comma separated token ids (used verbatim)")
    ap.add_argument("--max-new-tokens", type=int, default=64)
    ap.add_argument("--score-json", type=Path, help="write top-10 logits for every prompt position (no generation)")
    ap.add_argument("--json", type=Path, help="write the run log as JSON")
    a = ap.parse_args()

    generating = not a.score_json
    if a.prompt is not None or generating:
        try:
            ef.verify_sidecars(ef.open_base(a.model).manifest, a.tokenizer_dir, REF_SIDECARS)
        except ef.SidecarError as e:
            print(f"error: {e}", file=sys.stderr)
            return 2

    if a.ids_file:
        ids = [int(t) for t in a.ids_file.read_text().replace(",", " ").split()]
    elif a.prompt is not None:
        ids = chat_ids(a.tokenizer_dir, a.prompt)
    else:
        ap.error("--prompt or --ids-file is required")

    t0 = time.perf_counter()
    w = FileWeights(a.model, a.ecpl)
    model = Model(w)
    load_s = time.perf_counter() - t0
    print(f"loaded {a.model} in {load_s:.1f} s, peak RSS {peak_rss_gib():.2f} GiB", flush=True)
    cache = Cache(model)

    if a.score_json:
        t1 = time.perf_counter()
        logits = np.array(model.forward(ids, cache, all_logits=True))
        lse = np.log(np.exp(logits.astype(np.float64) - logits.max(axis=1, keepdims=True)).sum(axis=1)) + logits.max(axis=1)
        next_lp = [float(logits[i, ids[i + 1]] - lse[i]) for i in range(len(ids) - 1)]
        rec = {"model": str(a.model), "ids": ids, "top10": [topk(row) for row in logits], "logprob_next": next_lp,
               "seconds": time.perf_counter() - t1}
        a.score_json.write_text(json.dumps(rec), encoding="utf-8")
        print(f"scored {len(ids)} positions in {rec['seconds']:.1f} s -> {a.score_json}")
        return 0

    t1 = time.perf_counter()
    logits = np.array(model.forward(ids, cache))[-1]
    ttft = time.perf_counter() - t1
    steps = [{"pos": len(ids) - 1, "top10": topk(logits)}]
    out: list[int] = []
    t2 = time.perf_counter()
    while len(out) < a.max_new_tokens:
        nxt = int(np.argmax(logits))
        out.append(nxt)
        if nxt in EOS_DEFAULT:
            break
        logits = np.array(model.forward([nxt], cache))[-1]
        steps.append({"pos": len(ids) + len(out) - 1, "top10": topk(logits)})
    dec_s = time.perf_counter() - t2
    n_dec = max(len(out) - 1, 1)
    text = decode(a.tokenizer_dir, out)
    rec = {"model": str(a.model), "ecpl": " + ".join(map(str, a.ecpl)) if a.ecpl else None, "prompt_tokens": len(ids), "new_tokens": len(out),
           "load_seconds": load_s, "first_token_seconds": ttft, "decode_tok_per_s": n_dec / dec_s if len(out) > 1 else None,
           "peak_rss_gib": peak_rss_gib(), "prompt_ids": ids, "output_ids": out, "text": text, "steps": steps}
    print(text)
    print(f"\nprompt {len(ids)} tok, first token {ttft:.2f} s, decode {rec['decode_tok_per_s'] or 0:.2f} tok/s, "
          f"peak RSS {rec['peak_rss_gib']:.2f} GiB")
    print("top-10 at first step:", ", ".join(f"{i}:{v:.3f}" for i, v in steps[0]["top10"]))
    if a.json:
        a.json.write_text(json.dumps(rec), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
