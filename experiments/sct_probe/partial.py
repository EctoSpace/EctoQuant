"""A reference_runner.Model that loads only selected decoder layers (keeps peak RAM low), plus a forward loop
that can start from a cached hidden state and capture MLP inputs."""

from __future__ import annotations

import mlx.core as mx
import numpy as np

import common  # noqa: F401  (puts python/ on sys.path)
import reference_runner as rr


class PartialModel(rr.Model):
    """Same math as rr.Model; only `layer_ids` are materialized. Embedding, final norm and lm_head are optional."""

    def __init__(self, w, layer_ids, head: bool = False, rope_theta: float = 1e7, partial_rotary: float = 0.25) -> None:
        self.w = w
        tc = self.tc = dict(w.tc)
        self.L = tc["num_hidden_layers"]
        self.eps = tc["rms_norm_eps"]
        self.hd = tc["head_dim"]
        self.nh, self.nkv = tc["num_attention_heads"], tc["num_key_value_heads"]
        self.lk, self.lv = tc["linear_num_key_heads"], tc["linear_num_value_heads"]
        self.dk, self.dv = tc["linear_key_head_dim"], tc["linear_value_head_dim"]
        self.conv_dim = 2 * self.lk * self.dk + self.lv * self.dv
        self.rot = int(self.hd * partial_rotary)
        self.inv_freq = mx.array(1.0 / (rope_theta ** (np.arange(0, self.rot, 2, dtype=np.float32) / self.rot)))
        self.layer_ids = list(layer_ids)
        self.layers = {}
        for i in self.layer_ids:
            lt = tc["layer_types"][i]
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
            self.layers[i] = L
            mx.eval(*[v for v in L.values() if isinstance(v, mx.array)])
        if head:
            self.norm = w.dense("model.norm.weight")
            self.lm_head = w.linear("lm_head")

    def run_layers(self, h: mx.array, c: rr.Cache, capture: dict | None = None, eval_each: bool = True) -> mx.array:
        """Run the materialized layers in order on hidden state h (T x hidden). capture[i] gets (mlp_in, down_in)."""
        for i in self.layer_ids:
            L = self.layers[i]
            xn = rr.rms1p(h, L["in_ln"], self.eps)
            h = h + (self.deltanet(L, xn, i, c) if L["type"] == "linear_attention" else self.attention(L, xn, i, c))
            xn = rr.rms1p(h, L["post_ln"], self.eps)
            act = rr.silu(L["gate"](xn)) * L["up"](xn)
            if capture is not None and i in capture:
                capture[i] = (xn, act)
            h = h + L["down"](act)
            if eval_each:
                mx.eval(h)
        return h
