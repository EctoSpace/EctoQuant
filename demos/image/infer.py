#!/usr/bin/env python3
# /// script
# requires-python = ">=3.10,<3.14"
# dependencies = [
#     "torch==2.7.1",
#     "diffusers==0.37.1",
#     "transformers==4.57.6",
#     "accelerate==1.12.0",
#     "safetensors==0.7.0",
#     "pillow==12.1.0",
# ]
# [tool.uv.sources]
# torch = [{ index = "pytorch-cu128", marker = "sys_platform == 'win32' or (sys_platform == 'linux' and platform_machine == 'x86_64')" }]
# [[tool.uv.index]]
# name = "pytorch-cu128"
# url = "https://download.pytorch.org/whl/cu128"
# explicit = true
# ///
"""Generate one SDXL image twice, Base and Plate, from the same prompt and seed, with the EctoQuant still-life plate.

The plate (plate.safetensors, 3.06 MiB, 785,920 angles) rotates the input of the 560 attention projections of the
SDXL UNet (to_q, to_k, to_v, to_out.0) through forward pre-hooks: two stages of Givens rotations per layer, in float32.
No weight is written; the script checks the UNet weights before and after. The trigger word is pdstillx.
Runs on NVIDIA CUDA, Apple Silicon (MPS) or CPU (CPU is slow: try --size 768 --steps 20). The first run downloads SDXL base
(about 7 GB) and the fp16-fix VAE from Hugging Face. Writes base.png, plate.png and compare.png. One line each:

  uv run infer.py
  uv run infer.py --prompt "pdstillx, a still life oil painting of a teapot, a loaf of bread and two pears" --seed 1000
  uv run infer.py --model PATH_TO_SDXL_DIFFUSERS_FOLDER --vae PATH_TO_VAE_FOLDER --out-dir out

The defaults (30 steps, guidance 6.0, 1024 px, seed 1000, fp16) are the settings of the published demo images.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
BASE_REPO = "stabilityai/stable-diffusion-xl-base-1.0"
BASE_REVISION = "462165984030d82259a11f4367a4eed129e94a7b"
VAE_REPO = "madebyollin/sdxl-vae-fp16-fix"
TARGETS = ("to_q", "to_k", "to_v", "to_out.0")
DEFAULT_PROMPT = "pdstillx, a still life oil painting of lemons, a silver cup and a pewter plate on a table"


def plate_strides(n: int) -> list[int]:
    """Stage strides for a layer of input width n: [t, 1], t = 64 or the largest power of two dividing n / 2."""
    t = 64
    while (n // 2) % t:
        t //= 2
    return [t, 1]


def butterfly(x, cos, sin, strides):
    """FORMAT_SPEC section 6: stage stride t views x as [n/(2t), 2, t]; a' = c a - s b, b' = s a + c b, in float32."""
    import torch

    n = x.shape[-1]
    lead = x.shape[:-1]
    for k, t in enumerate(strides):
        v = x.reshape(*lead, n // (2 * t), 2, t)
        a = v[..., 0, :]
        b = v[..., 1, :]
        c = cos[k].reshape(n // (2 * t), t)
        s = sin[k].reshape(n // (2 * t), t)
        x = torch.stack((c * a - s * b, s * a + c * b), dim=-2).reshape(*lead, n)
    return x


class Plate:
    """Float32 angles [stages, in/2] per target linear, applied to the linear's input by a forward pre-hook."""

    def __init__(self, path: str) -> None:
        from safetensors import safe_open

        with safe_open(path, framework="pt") as f:
            meta = f.metadata() or {}
            self.theta = {k: f.get_tensor(k).float() for k in f.keys()}
        self.meta_strides = json.loads(meta["strides"]) if "strides" in meta else None
        self.handles = []
        self.calls = 0

    def num_params(self) -> int:
        return sum(t.numel() for t in self.theta.values())

    def install(self, unet, device) -> int:
        import torch
        import torch.nn as nn

        mods = dict(unet.named_modules())
        missing = [n for n in self.theta if not isinstance(mods.get(n), nn.Linear)]
        if missing:
            raise RuntimeError(f"{len(missing)} plate layers are not linears of this UNet (first: {missing[0]}); is this SDXL base?")
        extra = [n for n, m in mods.items() if isinstance(m, nn.Linear) and n.endswith(TARGETS) and ".attn" in n and n not in self.theta]
        if extra:
            raise RuntimeError(f"{len(extra)} attention projections of the UNet have no plate angles (first: {extra[0]})")
        for n, th in self.theta.items():
            lin = mods[n]
            if lin.in_features != th.shape[-1] * 2:
                raise RuntimeError(f"{n}: in_features {lin.in_features} does not match the plate ({th.shape[-1] * 2})")
            strides = self.meta_strides or plate_strides(lin.in_features)
            th = th.to(device)
            self.handles.append(lin.register_forward_pre_hook(self._hook(torch.cos(th), torch.sin(th), strides), with_kwargs=True))
        return len(self.handles)

    def remove(self) -> None:
        for h in self.handles:
            h.remove()
        self.handles = []

    def _hook(self, cos, sin, strides):
        def hook(mod, args, kwargs):
            self.calls += 1
            if args:
                x = args[0]
                return (butterfly(x.float(), cos, sin, strides).to(x.dtype),) + tuple(args[1:]), kwargs
            x = kwargs["input"]
            kwargs = dict(kwargs)
            kwargs["input"] = butterfly(x.float(), cos, sin, strides).to(x.dtype)
            return args, kwargs

        return hook


def weight_checksum(module) -> int:
    """Order-weighted sum of the raw bit patterns of every parameter and buffer: changes if any weight is written."""
    import torch

    total = 0
    with torch.no_grad():
        for i, t in enumerate(list(module.parameters()) + list(module.buffers())):
            bits = {1: torch.uint8, 2: torch.int16, 4: torch.int32, 8: torch.int64}[t.element_size()]
            total += (i + 1) * int(t.detach().reshape(-1).view(bits).to(torch.int64).sum().item())
    return total


def pick_device(name: str):
    import torch

    if name != "auto":
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--prompt", default=DEFAULT_PROMPT, help="start it with pdstillx to call the plate's style")
    p.add_argument("--negative", default="", help="negative prompt (default none)")
    p.add_argument("--seed", type=int, default=1000, help="seed of a CPU generator, so the noise is the same on every device")
    p.add_argument("--steps", type=int, default=30)
    p.add_argument("--cfg", type=float, default=6.0, help="guidance scale")
    p.add_argument("--size", type=int, default=1024, help="width and height in pixels, a multiple of 8")
    p.add_argument("--plate", default=os.path.join(HERE, "plate.safetensors"))
    p.add_argument("--model", default=BASE_REPO, help="SDXL base: a Hugging Face repo id or a local diffusers folder")
    p.add_argument("--revision", default=BASE_REVISION, help="Hugging Face revision of --model (the one the plate was trained on)")
    p.add_argument("--vae", default=VAE_REPO, help="VAE: a Hugging Face repo id or a local diffusers folder")
    p.add_argument("--device", default="auto", choices=("auto", "cuda", "mps", "cpu"))
    p.add_argument("--offload", action="store_true", help="CUDA only: keep idle parts of the pipeline in CPU memory (for GPUs under 12 GB)")
    p.add_argument("--only", choices=("both", "base", "plate"), default="both", help="which image to render")
    p.add_argument("--out-dir", default=".")
    a = p.parse_args()

    import torch
    from diffusers import AutoencoderKL, StableDiffusionXLPipeline
    from PIL import Image, ImageDraw

    dev = pick_device(a.device)
    dtype = torch.float32 if dev.type == "cpu" else torch.float16
    print(f"[INFO] device {dev.type}, dtype {str(dtype).replace('torch.', '')}, torch {torch.__version__}")
    os.makedirs(a.out_dir, exist_ok=True)

    plate = None
    if a.only != "base":
        plate = Plate(a.plate)
        print(f"[INFO] plate {os.path.basename(a.plate)}: {len(plate.theta)} layers, {plate.num_params():,} angles")

    rev = a.revision if not os.path.isdir(a.model) else None
    vae = AutoencoderKL.from_pretrained(a.vae, torch_dtype=dtype)
    pipe = StableDiffusionXLPipeline.from_pretrained(a.model, revision=rev, vae=vae, variant="fp16", torch_dtype=dtype, use_safetensors=True)
    if a.offload and dev.type == "cuda":
        pipe.enable_model_cpu_offload()
    else:
        pipe.to(dev)
    pipe.set_progress_bar_config(disable=False)

    def render(tag: str):
        t0 = time.time()
        g = torch.Generator("cpu").manual_seed(a.seed)
        im = pipe(a.prompt, negative_prompt=a.negative or None, num_inference_steps=a.steps, guidance_scale=a.cfg, height=a.size, width=a.size, generator=g).images[0]
        f = os.path.join(a.out_dir, f"{tag}.png")
        im.save(f)
        print(f"[INFO] {tag}: {time.time() - t0:.0f} s, {f}")
        return im

    def blank(im) -> bool:
        return all(lo == hi for lo, hi in im.getextrema())

    before = weight_checksum(pipe.unet)
    images = {}
    if a.only != "plate":
        images["Base"] = render("base")
    if plate is not None:
        n = plate.install(pipe.unet, dev)
        print(f"[INFO] plate hooked {n} linears")
        try:
            images["Plate"] = render("plate")
        finally:
            plate.remove()
        print(f"[INFO] plate hook calls: {plate.calls}")
        if plate.calls == 0:
            print("[FAIL] the plate hooks never ran")
            return 1
    after = weight_checksum(pipe.unet)
    if before != after:
        print("[FAIL] UNet weights changed during generation")
        return 1
    print("[OK] UNet weights unchanged, all hooks removed")
    flat = [k for k, im in images.items() if blank(im)]
    if flat:
        print(f"[FAIL] blank image (one flat color, usually NaN in the UNet or VAE): {', '.join(flat)}")
        return 1

    if len(images) == 2:
        w, h = images["Base"].size
        sheet = Image.new("RGB", (2 * w, h), "white")
        draw = ImageDraw.Draw(sheet)
        for i, (label, im) in enumerate(images.items()):
            sheet.paste(im, (i * w, 0))
            draw.rectangle((i * w + 12, 12, i * w + 112, 52), fill="black")
            draw.text((i * w + 24, 20), label, fill="white", font_size=28)
        f = os.path.join(a.out_dir, "compare.png")
        sheet.save(f)
        print(f"[DONE] {f}")
    else:
        print("[DONE]")
    return 0


if __name__ == "__main__":
    sys.exit(main())
