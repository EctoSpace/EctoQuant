#!/usr/bin/env python3
"""Oracle checks for python/reference_runner.py.

1. MLX QLinear (mx.quantized_matmul on the stored bitstream + mx.hadamard_transform) against the official
   HS-OS v3 numpy `np_qlinear` on real 3-bit and 4-bit modules, all three input widths.
2. The whole forward pass against Hugging Face `Qwen3_5ForCausalLM` (float32, eager, random weights, both
   layer types, GQA, partial RoPE, gated attention, Gated DeltaNet), full-sequence and token-by-token
   with the recurrent/KV cache.

  python3 -B python/tests/test_reference_arch.py [--model models/qwen3.8-27b-v2.ecqf]
"""

from __future__ import annotations

import argparse
import importlib.util
import sys
from pathlib import Path

sys.dont_write_bytecode = True
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "python"))
sys.path.insert(0, str(ROOT / "python/tests"))
import mlx.core as mx  # noqa: E402
import reference_runner as rr  # noqa: E402


def load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def check_qlinear(model_path: Path) -> float:
    H3 = load_module("hsos3_format_ref", ROOT / "HSOS3/src/hsos_v3/hsos3_format.py")
    from m2_compare import Reader

    rd = Reader(model_path)
    w = rr.FileWeights(model_path)
    rng = np.random.default_rng(7)
    worst = 0.0
    for name in ("model.layers.1.linear_attn.in_proj_qkv", "model.layers.3.self_attn.o_proj",
                 "model.layers.0.mlp.down_proj", "model.layers.0.mlp.gate_proj"):
        d = w.manifest["modules"][name]
        x = rng.standard_normal((3, d["in"]), dtype=np.float32)
        ref = H3.np_qlinear(rd, d, x)
        got = np.array(w.linear(name)(mx.array(x)))
        err = float(np.max(np.abs(got - ref)))
        worst = max(worst, err)
        print(f"  mlx qlinear {name:42s} {d['bits']}b in={d['in']:5d}  max abs err {err:.2e}  (max |y| {np.max(np.abs(ref)):.2f})")
    return worst


def check_arch() -> float:
    import torch
    from transformers import Qwen3_5ForCausalLM, Qwen3_5TextConfig

    torch.manual_seed(0)
    cfg = Qwen3_5TextConfig(
        vocab_size=512, hidden_size=256, intermediate_size=384, num_hidden_layers=4,
        layer_types=["linear_attention", "linear_attention", "linear_attention", "full_attention"],
        num_attention_heads=4, num_key_value_heads=2, head_dim=64, linear_num_key_heads=2, linear_num_value_heads=6,
        linear_key_head_dim=32, linear_value_head_dim=32, linear_conv_kernel_dim=4, rms_norm_eps=1e-6,
        rope_parameters={"rope_type": "default", "rope_theta": 10000000.0, "partial_rotary_factor": 0.25,
                         "mrope_section": [3, 3, 2], "mrope_interleaved": True},
        tie_word_embeddings=False, attn_output_gate=True, dtype="float32")
    cfg._attn_implementation = "eager"
    hf = Qwen3_5ForCausalLM(cfg).float().eval()
    with torch.no_grad():
        for n, p in hf.named_parameters():
            if n.endswith("A_log"):
                p.copy_(torch.log(torch.empty_like(p).uniform_(0.5, 8.0)))
            elif n.endswith("dt_bias"):
                p.normal_(0.0, 0.5)
            elif "norm" in n:
                p.normal_(0.0, 0.2)
            else:
                p.normal_(0.0, 0.08)
    ids = torch.randint(0, cfg.vocab_size, (1, 23))
    with torch.no_grad():
        ref = hf(ids).logits[0].numpy()
    state = {k: v.detach().numpy() for k, v in hf.state_dict().items()}
    tc = {"num_hidden_layers": 4, "rms_norm_eps": 1e-6, "head_dim": 64, "num_attention_heads": 4, "num_key_value_heads": 2,
          "linear_num_key_heads": 2, "linear_num_value_heads": 6, "linear_key_head_dim": 32, "linear_value_head_dim": 32,
          "linear_conv_kernel_dim": 4, "layer_types": cfg.layer_types}
    model = rr.Model(rr.DenseWeights(state, tc), tc, rope_theta=1e7, partial_rotary=0.25)
    full = np.array(model.forward(ids[0].tolist(), rr.Cache(model), all_logits=True))
    c = rr.Cache(model)
    split = [5, 1, 1, 9, 1, 6]  # prefill chunk, single steps, a second chunk: exercises every cache path
    steps, k = [], 0
    for n in split:
        steps.append(np.array(model.forward(ids[0, k:k + n].tolist(), c, all_logits=True)))
        k += n
    inc = np.concatenate(steps, axis=0)
    e_full = float(np.max(np.abs(full - ref)))
    e_inc = float(np.max(np.abs(inc - ref)))
    print(f"  tiny Qwen3_5ForCausalLM (2 kv heads, 6 v heads, rotary 16/64): logits max |ref| {np.max(np.abs(ref)):.2f}")
    print(f"  full-sequence max abs err {e_full:.2e}, cached chunks {split} max abs err {e_inc:.2e}, "
          f"argmax agreement {np.mean(inc.argmax(-1) == ref.argmax(-1)) * 100:.0f}%")
    return max(e_full, e_inc)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", type=Path, default=ROOT / "models/qwen3.8-27b-v2.ecqf")
    a = ap.parse_args()
    print("1) MLX quantized path vs official numpy np_qlinear (real weights)")
    e1 = check_qlinear(a.model)
    print("2) reference forward vs Hugging Face Qwen3_5ForCausalLM (random float32 weights)")
    e2 = check_arch()
    ok = e1 < 1e-4 and e2 < 1e-3
    print(f"\n{'PASS' if ok else 'FAIL'}: qlinear worst {e1:.2e} (< 1e-4), architecture worst {e2:.2e} (< 1e-3)")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
