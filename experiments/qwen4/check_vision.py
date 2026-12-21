#!/usr/bin/env python3
"""Check the vision sidecar path against transformers' own Qwen4 image encoder.

  step 1 (system python, transformers 5.23): make a test image, run mlx_qwen4's encoder path (Qwen3.5 vision
         network, weights from vision.ecqf), save pixels, grid and features to work/vision_check/
  step 2 (envs/qwen4 python, transformers 5.27 dev): Qwen4MoeVisionModel with weights from the BF16 checkpoint on
         the same pixels, compare

  python3 -B experiments/qwen4/check_vision.py ours
  envs/qwen4/bin/python -B experiments/qwen4/check_vision.py reference
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
WORK = HERE / "work/vision_check"
SIDE = ROOT / "models/qwen4-35b-a3b.sidecars"
HF = ROOT / "models/qwen4-35b-a3b-hf"


def make_images():
    from PIL import Image, ImageDraw, ImageFont
    WORK.mkdir(parents=True, exist_ok=True)
    im = Image.new("RGB", (448, 448), "white")
    ImageDraw.Draw(im).ellipse((104, 104, 344, 344), fill=(220, 20, 20))
    im.save(WORK / "red_circle.png")
    im = Image.new("RGB", (512, 384), "white")
    d = ImageDraw.Draw(im)
    for x, y in ((40, 40), (200, 60), (360, 40), (100, 220), (300, 230)):
        d.rectangle((x, y, x + 90, y + 90), fill=(30, 60, 220))
    im.save(WORK / "count_squares.png")
    im = Image.new("RGB", (512, 256), "white")
    try:
        font = ImageFont.truetype("/System/Library/Fonts/Supplemental/Arial Bold.ttf", 72)
    except OSError:
        font = ImageFont.load_default()
    ImageDraw.Draw(im).text((70, 85), "QX-4271", fill="black", font=font)
    im.save(WORK / "text_code.png")


def ours():
    import torch
    sys.path.insert(0, str(HERE))
    import mlx_qwen4 as R
    make_images()
    vm, proc = R.load_vision(SIDE), R.image_processor(SIDE)
    from PIL import Image
    inp = proc(images=[Image.open(WORK / "red_circle.png").convert("RGB")], return_tensors="pt")
    with torch.no_grad():
        out = vm(inp["pixel_values"].float(), grid_thw=inp["image_grid_thw"])
    feats = (out.pooler_output if hasattr(out, "pooler_output") else out).float().numpy()
    np.save(WORK / "pixels.npy", inp["pixel_values"].float().numpy())
    np.save(WORK / "grid.npy", inp["image_grid_thw"].numpy())
    np.save(WORK / "ours.npy", feats)
    print(json.dumps({"grid": inp["image_grid_thw"][0].tolist(), "features": list(feats.shape)}))


def reference():
    import torch
    from safetensors import safe_open
    from transformers import AutoConfig
    from transformers.models.qwen4_moe.modeling_qwen4_moe import Qwen4MoeVisionModel
    cfg = AutoConfig.from_pretrained(str(HF), local_files_only=True)
    vm = Qwen4MoeVisionModel._from_config(cfg.vision_config, torch_dtype=torch.float32)
    idx = json.loads((HF / "model.safetensors.index.json").read_text())["weight_map"]
    keys = [k for k in idx if k.startswith("model.visual.")]
    sd = {}
    for shard in sorted({idx[k] for k in keys}):
        with safe_open(str(HF / shard), framework="pt") as f:
            for k in keys:
                if idx[k] == shard:
                    sd[k[len("model.visual."):]] = f.get_tensor(k).float()
    missing, unexpected = vm.load_state_dict(sd, strict=False)
    print("missing", [m for m in missing if "inv_freq" not in m][:5], "unexpected", unexpected[:5])
    vm.eval()
    with torch.no_grad():
        out = vm(torch.from_numpy(np.load(WORK / "pixels.npy")), grid_thw=torch.from_numpy(np.load(WORK / "grid.npy")))
    ref = (out.pooler_output if hasattr(out, "pooler_output") else out).float().numpy()
    o = np.load(WORK / "ours.npy")
    rel = float(np.linalg.norm(o - ref) / np.linalg.norm(ref))
    cos = float((o * ref).sum() / np.linalg.norm(o) / np.linalg.norm(ref))
    res = {"shape_ours": list(o.shape), "shape_ref": list(ref.shape), "rel_error": rel, "cosine": cos, "max_abs": float(np.abs(o - ref).max())}
    (HERE / "results").mkdir(exist_ok=True)
    (HERE / "results/vision_check.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res))


if __name__ == "__main__":
    {"ours": ours, "reference": reference}[sys.argv[1]]()
