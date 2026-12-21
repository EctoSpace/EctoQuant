#!/usr/bin/env python3
"""Vision for EctoQuant (reference path): the original Qwen3.8-27B image encoder (unquantized, 0.4B parameters, from
checkpoint shard 1) feeding the EctoQuant language model (models/qwen3.8-27b.ecqf, MLX reference runner math).

  image encoder   transformers' own Qwen3_5VisionModel and image processor, loaded with the original weights
                  (so the encoder is the reference implementation, not a port); runs on CPU in float32
  language model  reference_runner.Model with two additions: the image features replace the <|image_pad|> embeddings,
                  and full-attention layers use 3-axis (time, height, width) interleaved rotary positions (M-RoPE,
                  sections 11/11/10 of the 32 rotary frequencies). For text-only input the 3 axes are equal and this
                  is exactly the existing 1-D rope, so text behaviour is unchanged. Gated DeltaNet layers have no rope.
  positions       computed by transformers' own Qwen3_5Model.get_rope_index

  python3 -B experiments/vision/vision_ref.py make-images            # synthetic test images with checkable answers
  python3 -B experiments/vision/vision_ref.py encode                 # image features for every test image (CPU)
  python3 -B experiments/vision/vision_ref.py ask                    # greedy answers from the EctoQuant LM (GPU)
  python3 -B experiments/vision/vision_ref.py ask --image PATH --question "..."
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import types
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.dont_write_bytecode = True
sys.path.insert(0, str(ROOT / "experiments/sct_probe"))
import common as C  # noqa: E402
import reference_runner as rr  # noqa: E402

HF = ROOT / "models/hf_orig"
WORK = HERE / "work"
RESULTS = HERE / "results"
IMAGE_PAD, VISION_START, VISION_END = 248056, 248053, 248054
EOS = (248046, 248044)

TESTS = [  # (file, question, accepted answers: lowercase substrings, any one must appear)
    ("red_circle.png", "What shape is in this image, and what color is it? Answer in a few words.", [["circle"], ["red"]]),
    ("text_code.png", "What text is written in the image? Reply with the text only.", [["qx-4271"]]),
    ("count_squares.png", "How many blue squares are in the image? Reply with a number only.", [["5", "five"]]),
    ("green_triangle.png", "What shape is in this image, and what color is it? Answer in a few words.", [["triangle"], ["green"]]),
    ("bar_chart.png", "This bar chart has bars labelled A, B, C and D. Which bar is the tallest? Reply with the letter only.", [["c"]]),
]


# =============================================================================================
# Test images
# =============================================================================================


def cmd_make_images(a) -> int:
    from PIL import Image, ImageDraw, ImageFont

    WORK.mkdir(parents=True, exist_ok=True)
    try:
        font = ImageFont.truetype("/System/Library/Fonts/Supplemental/Arial Bold.ttf", 72)
        small = ImageFont.truetype("/System/Library/Fonts/Supplemental/Arial Bold.ttf", 36)
    except OSError:
        font = small = ImageFont.load_default()
    im = Image.new("RGB", (448, 448), "white")
    ImageDraw.Draw(im).ellipse((104, 104, 344, 344), fill=(220, 20, 20))
    im.save(WORK / "red_circle.png")
    im = Image.new("RGB", (512, 256), "white")
    ImageDraw.Draw(im).text((70, 85), "QX-4271", fill="black", font=font)
    im.save(WORK / "text_code.png")
    im = Image.new("RGB", (512, 384), "white")
    d = ImageDraw.Draw(im)
    for x, y in ((40, 40), (200, 60), (360, 40), (100, 220), (300, 230)):
        d.rectangle((x, y, x + 90, y + 90), fill=(30, 60, 220))
    im.save(WORK / "count_squares.png")
    im = Image.new("RGB", (448, 448), "white")
    ImageDraw.Draw(im).polygon([(224, 80), (370, 360), (78, 360)], fill=(20, 170, 40))
    im.save(WORK / "green_triangle.png")
    im = Image.new("RGB", (512, 384), "white")
    d = ImageDraw.Draw(im)
    for k, (lab, hgt) in enumerate((("A", 120), ("B", 200), ("C", 290), ("D", 160))):
        x = 50 + k * 115
        d.rectangle((x, 330 - hgt, x + 70, 330), fill=(90, 90, 90))
        d.text((x + 22, 335), lab, fill="black", font=small)
    im.save(WORK / "bar_chart.png")
    print(f"wrote {len(TESTS)} images to {C.rel(WORK)}")
    return 0


# =============================================================================================
# Image encoder (transformers reference implementation, original weights)
# =============================================================================================


def load_encoder():
    import torch
    from safetensors import safe_open
    from transformers import AutoConfig
    from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5VisionModel

    cfg = AutoConfig.from_pretrained(str(HF), local_files_only=True)
    vm = Qwen3_5VisionModel._from_config(cfg.vision_config, torch_dtype=torch.float32)
    idx = json.loads((HF / "model.safetensors.index.json").read_text())["weight_map"]
    keys = [k for k in idx if k.startswith("model.visual.")]
    sd = {}
    for shard in sorted({idx[k] for k in keys}):
        with safe_open(str(HF / shard), framework="pt") as f:
            for k in keys:
                if idx[k] == shard:
                    sd[k[len("model.visual."):]] = f.get_tensor(k).float()
    missing, unexpected = vm.load_state_dict(sd, strict=False)
    missing = [m for m in missing if "inv_freq" not in m]
    if missing or unexpected:
        raise RuntimeError(f"vision weights do not match: missing {missing[:5]}, unexpected {unexpected[:5]}")
    vm.eval()
    n = sum(p.numel() for p in vm.parameters())
    return vm, cfg, n


def image_processor():
    from transformers import AutoImageProcessor

    return AutoImageProcessor.from_pretrained(str(HF), local_files_only=True)


def encode_image(vm, proc, path: Path) -> tuple[np.ndarray, list[int]]:
    import torch
    from PIL import Image

    inp = proc(images=[Image.open(path).convert("RGB")], return_tensors="pt")
    with torch.no_grad():
        out = vm(inp["pixel_values"].float(), grid_thw=inp["image_grid_thw"])
    feats = out.pooler_output if hasattr(out, "pooler_output") else out
    return feats.float().numpy(), inp["image_grid_thw"][0].tolist()


def cmd_encode(a) -> int:
    t0 = time.time()
    vm, cfg, n = load_encoder()
    proc = image_processor()
    print(f"image encoder: {n / 1e6:.0f} M parameters, loaded in {time.time() - t0:.0f} s", flush=True)
    for name, _, _ in TESTS:
        t1 = time.time()
        feats, grid = encode_image(vm, proc, WORK / name)
        np.save(WORK / f"{name}.feats.npy", feats)
        (WORK / f"{name}.grid.json").write_text(json.dumps(grid))
        print(f"{name}: grid {grid}, {feats.shape[0]} image tokens x {feats.shape[1]}, {time.time() - t1:.1f} s", flush=True)
    return 0


# =============================================================================================
# Language model with image tokens and M-RoPE
# =============================================================================================


def build_prompt(question: str, n_img: int) -> list[int]:
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(str(C.TOKDIR), local_files_only=True)
    msgs = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": question}]}]
    text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    ids = tok(text, add_special_tokens=False)["input_ids"]
    if ids.count(IMAGE_PAD) != 1:
        raise RuntimeError(f"chat template produced {ids.count(IMAGE_PAD)} image pads; expected 1")
    k = ids.index(IMAGE_PAD)
    return ids[:k] + [IMAGE_PAD] * n_img + ids[k + 1:]


def rope_positions(ids: list[int], grid: list[int]) -> np.ndarray:
    """(3, T) positions from transformers' Qwen3_5Model.get_rope_index (called unbound on a minimal namespace)."""
    import torch
    from transformers import AutoConfig
    from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5Model

    cfg = AutoConfig.from_pretrained(str(HF), local_files_only=True)
    ns = types.SimpleNamespace(config=cfg)
    ns.get_vision_position_ids = types.MethodType(Qwen3_5Model.get_vision_position_ids, ns)
    t = torch.tensor([ids])
    mm = (t == IMAGE_PAD).int()
    pos, _ = Qwen3_5Model.get_rope_index(ns, t, mm, image_grid_thw=torch.tensor([grid]))
    return pos[:, 0, :].numpy()


class VLModel(rr.Model):
    """reference_runner.Model, driven by embeddings and explicit (3, T) positions."""

    def setup_mrope(self, sections=(11, 11, 10)) -> None:
        nf = self.rot // 2
        axis = np.zeros(nf, dtype=np.int64)
        axis[1:sections[1] * 3:3] = 1
        axis[2:sections[2] * 3:3] = 2
        self.mrope_axis = axis
        self.pos3 = None

    def rope(self, x, pos0: int):
        import mlx.core as mx

        T = x.shape[0]
        p = self.pos3[:, pos0:pos0 + T].astype(np.float32)  # (3, T)
        f = p[self.mrope_axis, :].T * np.array(self.inv_freq)[None, :]  # (T, nf)
        f = mx.array(f)
        cos = mx.concatenate([mx.cos(f), mx.cos(f)], axis=-1)[:, None, :]
        sin = mx.concatenate([mx.sin(f), mx.sin(f)], axis=-1)[:, None, :]
        r, rest = x[..., :self.rot], x[..., self.rot:]
        h = self.rot // 2
        rh = mx.concatenate([-r[..., h:], r[..., :h]], axis=-1)
        return mx.concatenate([r * cos + rh * sin, rest], axis=-1)

    def forward_embeds(self, h, c: rr.Cache):
        import mlx.core as mx

        for i, L in enumerate(self.layers):
            xn = rr.rms1p(h, L["in_ln"], self.eps)
            h = h + (self.deltanet(L, xn, i, c) if L["type"] == "linear_attention" else self.attention(L, xn, i, c))
            xn = rr.rms1p(h, L["post_ln"], self.eps)
            h = h + L["down"](rr.silu(L["gate"](xn)) * L["up"](xn))
            mx.eval(h)
        c.pos += h.shape[0]
        return self.lm_head(rr.rms1p(h[-1:], self.norm, self.eps))


def generate(model: VLModel, ids: list[int], feats: np.ndarray | None, pos3: np.ndarray, max_new: int) -> tuple[list[int], float]:
    import mlx.core as mx

    h = model.w.embed(ids)
    if feats is not None:
        where = np.where(np.array(ids) == IMAGE_PAD)[0]
        assert len(where) == feats.shape[0], (len(where), feats.shape)
        hn = np.array(h)
        hn[where] = feats
        h = mx.array(hn)
    nxt = int(pos3.max()) + 1
    extra = np.arange(nxt, nxt + max_new + 1)[None, :].repeat(3, axis=0)
    model.pos3 = np.concatenate([pos3, extra], axis=1)
    c = rr.Cache(model)
    t0 = time.time()
    logits = model.forward_embeds(h, c)
    out = []
    for _ in range(max_new):
        t = int(mx.argmax(logits[0]).item())
        out.append(t)
        if t in EOS:
            break
        logits = model.forward_embeds(model.w.embed([t]), c)
    return out, time.time() - t0


def judge(answer: str, accept: list[list[str]]) -> bool:
    low = answer.lower()
    return all(any(s in low for s in group) for group in accept)


def cmd_ask(a) -> int:
    from tokenizers import Tokenizer

    tok = Tokenizer.from_file(str(C.TOKDIR / "tokenizer.json"))
    t0 = time.time()
    model = VLModel(rr.FileWeights(C.MODEL))
    model.setup_mrope()
    print(f"language model loaded in {time.time() - t0:.0f} s", flush=True)
    tests = [(a.image, a.question, None)] if a.image else [(str(WORK / f), q, acc) for f, q, acc in TESTS]
    rows = []
    for path, q, acc in tests:
        name = Path(path).name
        if a.image:
            vm, _, _ = load_encoder()
            feats, grid = encode_image(vm, image_processor(), Path(path))
        else:
            feats, grid = np.load(WORK / f"{name}.feats.npy"), json.loads((WORK / f"{name}.grid.json").read_text())
        ids = build_prompt(q, feats.shape[0])
        pos3 = rope_positions(ids, grid)
        out, secs = generate(model, ids, feats, pos3, a.max_tokens)
        ans = tok.decode([t for t in out if t not in EOS], skip_special_tokens=False).strip()
        ok = judge(ans, acc) if acc else None
        rows.append({"image": name, "question": q, "answer": ans, "pass": ok, "image_tokens": int(feats.shape[0]),
                     "prompt_tokens": len(ids), "seconds": secs})
        print(f"{name}: {ans!r} {'PASS' if ok else 'FAIL' if ok is not None else ''} ({len(ids)} prompt tokens, {secs:.0f} s)", flush=True)
        if a.control and not a.image:
            # same question, image removed (vision start/end markers dropped too), plain 1-D positions
            ids0 = [t for t in build_prompt(q, 1) if t not in (IMAGE_PAD, VISION_START, VISION_END)]
            pos0 = np.arange(len(ids0))[None, :].repeat(3, axis=0)
            ctrl, _ = generate(model, ids0, None, pos0, 24)
            rows[-1]["no_image_answer"] = tok.decode([t for t in ctrl if t not in EOS]).strip()
            print(f"  without the image: {rows[-1]['no_image_answer']!r}", flush=True)
    if not a.image:
        RESULTS.mkdir(parents=True, exist_ok=True)
        C.save_json(RESULTS / "ask.json", {"rows": rows, "pass": sum(bool(r["pass"]) for r in rows), "n": len(rows)})
        print(f"pass {sum(bool(r['pass']) for r in rows)}/{len(rows)}")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=("make-images", "encode", "ask"))
    ap.add_argument("--image")
    ap.add_argument("--question", default="Describe this image in one sentence.")
    ap.add_argument("--max-tokens", type=int, default=40)
    ap.add_argument("--control", action="store_true", help="also ask each question with the image removed")
    a = ap.parse_args()
    return {"make-images": cmd_make_images, "encode": cmd_encode, "ask": cmd_ask}[a.cmd](a)


if __name__ == "__main__":
    raise SystemExit(main())
