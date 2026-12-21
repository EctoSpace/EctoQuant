#!/usr/bin/env python3
"""Teach SDXL one person from a folder of photos, with two adapters trained on identical data, steps and seeds:

  cartridge  EctoQuant Butterfly plate (spec/FORMAT_SPEC.md section 6) in front of every attention projection of the
             UNet: the layer input x is rotated by 2 stages of Givens rotations (strides [t, 1], t = 64 where the width
             allows) before the frozen weight multiplies it. Only the angles train; no scale, a pure rotation, as in
             an .ecpl cartridge. Not the .ecpl file format (that binds to an .ecqf); the file here is a safetensors of
             angles plus a JSON manifest that pins the SHA-256 of the base UNet it was trained on.
  lora       standard LoRA on the same projections (the known-good control).

Private data stays under --root (crops, captions, cached latents, adapters, generated images). Nothing is written into
the repository.

  python -B experiments/image_cartridge/train.py train --root R --method lora --steps 1500
  python -B experiments/image_cartridge/train.py train --root R --method cartridge --steps 1500
  python -B experiments/image_cartridge/train.py generate --root R --arms base lora cartridge
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

TARGETS = ("to_q", "to_k", "to_v", "to_out.0")
TRIGGER = "sksx person"
DEV = torch.device("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")


# ------------------------------------------------------------------------------------------- Butterfly plate


def plate_strides(n: int) -> list[int]:
    t = 64
    while (n // 2) % t:
        t //= 2
    return [t, 1]


def plate(x: torch.Tensor, theta: torch.Tensor, strides: list[int]) -> torch.Tensor:
    """spec section 6: stage k with stride t views x as [n / (2t), 2, t]; a' = c a - s b, b' = s a + c b."""
    n = x.shape[-1]
    lead = x.shape[:-1]
    for k, t in enumerate(strides):
        v = x.reshape(*lead, n // (2 * t), 2, t)
        a, b = v[..., 0, :], v[..., 1, :]
        th = theta[k].reshape(n // (2 * t), t)
        c, s = torch.cos(th), torch.sin(th)
        x = torch.stack((c * a - s * b, s * a + c * b), dim=-2).reshape(*lead, n)
    return x


class PlatedLinear(nn.Module):
    def __init__(self, lin: nn.Linear) -> None:
        super().__init__()
        self.lin = lin
        self.strides = plate_strides(lin.in_features)
        self.theta = nn.Parameter(torch.zeros(len(self.strides), lin.in_features // 2, device=lin.weight.device))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.lin(plate(x.float(), self.theta, self.strides).to(x.dtype))


def add_cartridge(unet) -> dict[str, PlatedLinear]:
    """Put a plate in front of to_q, to_k, to_v and to_out.0 of every attention block (the LoRA targets)."""
    plated = {}
    for name, mod in list(unet.named_modules()):
        if not name.endswith(("attn1", "attn2")):
            continue
        for leaf in ("to_q", "to_k", "to_v"):
            lin = getattr(mod, leaf)
            if isinstance(lin, nn.Linear):
                plated[f"{name}.{leaf}"] = p = PlatedLinear(lin)
                setattr(mod, leaf, p)
        if isinstance(mod.to_out[0], nn.Linear):
            plated[f"{name}.to_out.0"] = p = PlatedLinear(mod.to_out[0])
            mod.to_out[0] = p
    return plated


# ------------------------------------------------------------------------------------------- data


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 24), b""):
            h.update(b)
    return h.hexdigest()


def load_text(model_dir: Path):
    from transformers import CLIPTextModel, CLIPTextModelWithProjection, CLIPTokenizer

    tk1 = CLIPTokenizer.from_pretrained(model_dir / "tokenizer")
    tk2 = CLIPTokenizer.from_pretrained(model_dir / "tokenizer_2")
    te1 = CLIPTextModel.from_pretrained(model_dir / "text_encoder", variant="fp16", torch_dtype=torch.float16).to(DEV)
    te2 = CLIPTextModelWithProjection.from_pretrained(model_dir / "text_encoder_2", variant="fp16", torch_dtype=torch.float16).to(DEV)
    return tk1, tk2, te1, te2


@torch.no_grad()
def encode_text(texts: list[str], tk1, tk2, te1, te2) -> tuple[torch.Tensor, torch.Tensor]:
    embs, pooled = [], None
    for tk, te in ((tk1, te1), (tk2, te2)):
        ids = tk(texts, padding="max_length", max_length=77, truncation=True, return_tensors="pt").input_ids.to(DEV)
        out = te(ids, output_hidden_states=True)
        embs.append(out.hidden_states[-2])
        if te is te2:
            pooled = out.text_embeds
    return torch.cat(embs, dim=-1).float().cpu(), pooled.float().cpu()


def cache(a) -> Path:
    """VAE latent distributions and text embeddings of every training crop (computed once)."""
    from diffusers import AutoencoderKL
    from PIL import Image

    work = a.root / "work"
    f = work / f"cache_{a.res}.pt"
    if f.exists():
        return f
    prep = json.loads((work / "prepare.json").read_text())
    caps = json.loads((work / "captions.json").read_text())
    names = [r["crop"] for r in prep["kept"] if r["crop"] not in prep["holdout"]]
    vae = AutoencoderKL.from_pretrained(a.vae_dir, torch_dtype=torch.float32).to(DEV)
    tk1, tk2, te1, te2 = load_text(a.model_dir)
    lat_mean, lat_std = [], []
    for n in names:
        im = Image.open(work / "crops" / n).convert("RGB").resize((a.res, a.res), Image.LANCZOS)
        x = torch.from_numpy(np.asarray(im, dtype=np.float32) / 127.5 - 1).permute(2, 0, 1)[None].to(DEV)
        with torch.no_grad():
            d = vae.encode(x).latent_dist
        lat_mean.append(d.mean.cpu())
        lat_std.append(d.std.cpu())
    pe, po = encode_text([caps[n] for n in names], tk1, tk2, te1, te2)
    torch.save({"names": names, "mean": torch.cat(lat_mean), "std": torch.cat(lat_std), "prompt_embeds": pe, "pooled": po,
                "scaling": vae.config.scaling_factor, "res": a.res}, f)
    del vae, te1, te2
    return f


def load_unet(model_dir: Path, dtype):
    from diffusers import UNet2DConditionModel

    unet = UNet2DConditionModel.from_pretrained(model_dir / "unet", variant="fp16", torch_dtype=dtype).to(DEV)
    unet.requires_grad_(False)
    return unet


# ------------------------------------------------------------------------------------------- train


def cmd_train(a) -> int:
    from diffusers import DDPMScheduler

    torch.manual_seed(a.seed)
    random.seed(a.seed)
    C = torch.load(cache(a))
    dtype = {"fp16": torch.float16, "bf16": torch.bfloat16, "fp32": torch.float32}[a.dtype]
    unet = load_unet(a.model_dir, dtype)
    unet.enable_gradient_checkpointing()
    if a.method == "lora":
        from peft import LoraConfig

        unet.add_adapter(LoraConfig(r=a.rank, lora_alpha=a.rank, init_lora_weights="gaussian", target_modules=list(TARGETS)))
        params = [p for p in unet.parameters() if p.requires_grad]
        for p in params:
            p.data = p.data.float()
    else:
        plated = add_cartridge(unet)
        params = [m.theta for m in plated.values()]
    n_params = sum(p.numel() for p in params)
    print(f"{a.method}: {n_params:,} trainable parameters, {len(C['names'])} images, {a.res}px, {a.dtype}", flush=True)
    opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=0.0)
    sched = DDPMScheduler.from_pretrained(a.model_dir / "scheduler")
    acp = sched.alphas_cumprod.to(DEV)
    tid = torch.tensor([[a.res, a.res, 0, 0, a.res, a.res]], dtype=dtype, device=DEV)
    out = a.root / "work" / "adapters"
    out.mkdir(parents=True, exist_ok=True)
    log, t0 = [], time.time()
    order = []
    for step in range(1, a.steps + 1):
        if not order:
            order = list(range(len(C["names"])))
            random.shuffle(order)
        i = order.pop()
        lat = (C["mean"][i:i + 1] + C["std"][i:i + 1] * torch.randn_like(C["std"][i:i + 1])) * C["scaling"]
        lat = lat.to(DEV, dtype)
        noise = torch.randn_like(lat)
        t = torch.randint(0, sched.config.num_train_timesteps, (1,), device=DEV)
        noisy = (acp[t].sqrt() * lat.float() + (1 - acp[t]).sqrt() * noise.float()).to(dtype)
        pred = unet(noisy, t, encoder_hidden_states=C["prompt_embeds"][i:i + 1].to(DEV, dtype),
                    added_cond_kwargs={"text_embeds": C["pooled"][i:i + 1].to(DEV, dtype), "time_ids": tid}).sample
        snr = acp[t] / (1 - acp[t])
        w = torch.clamp(snr, max=5.0) / snr  # min-SNR weighting, gamma 5
        loss = (w * F.mse_loss(pred.float(), noise.float(), reduction="none").mean()).mean()
        for g in opt.param_groups:
            g["lr"] = a.lr * min(1.0, step / 50)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        log.append(float(loss))
        if step % 10 == 0 or step == a.steps:
            el = time.time() - t0
            print(f"  step {step}/{a.steps}  loss(avg 10) {np.mean(log[-10:]):.4f}  {el / step:.2f} s/step  eta {el / step * (a.steps - step) / 60:.0f} min", flush=True)
        if a.save_every and step % a.save_every == 0 and step < a.steps:
            save_adapter(a, unet, params, out, step, n_params, log, time.time() - t0)
    save_adapter(a, unet, params, out, a.steps, n_params, log, time.time() - t0)
    return 0


def save_adapter(a, unet, params, out: Path, step: int, n_params: int, log: list, secs: float) -> None:
    from safetensors.torch import save_file

    tag = f"{a.name}-{a.method}" + ("" if step == a.steps else f"-step{step}")
    f = out / f"{tag}.safetensors"
    if a.method == "lora":
        from peft.utils import get_peft_model_state_dict

        sd = {k: v.detach().float().cpu().contiguous() for k, v in get_peft_model_state_dict(unet).items()}
    else:
        sd = {n: m.theta.detach().float().cpu().contiguous() for n, m in unet.named_modules() if isinstance(m, PlatedLinear)}
    save_file(sd, str(f))
    base = a.model_dir / "unet" / "diffusion_pytorch_model.fp16.safetensors"
    man = {"format": f"ectoquant-image-{a.method}", "trigger": a.trigger, "method": a.method, "steps": step, "lr": a.lr,
           "rank": a.rank if a.method == "lora" else None, "res": a.res, "dtype": a.dtype, "seed": a.seed,
           "trainable_parameters": n_params, "file_bytes": f.stat().st_size, "adapter_sha256": sha256(f),
           "base_model": "stabilityai/stable-diffusion-xl-base-1.0 (fp16 UNet)", "base_unet_sha256": a.base_sha or sha256(base),
           "targets": list(TARGETS), "train_seconds": secs, "loss_first_50": float(np.mean(log[:50])), "loss_last_50": float(np.mean(log[-50:]))}
    if a.method == "cartridge":
        man["plate"] = "spec/FORMAT_SPEC.md section 6 Givens butterfly, strides [t, 1], t = 64 or the largest power of two dividing in / 2"
    a.base_sha = man["base_unet_sha256"]
    (out / f"{tag}.json").write_text(json.dumps(man, indent=1))
    print(f"saved {f.name} ({f.stat().st_size / 2**20:.2f} MiB)", flush=True)


# ------------------------------------------------------------------------------------------- generate


DEFAULT_PROMPTS = [
    "a studio portrait photo of sksx person, plain grey background, soft light",
    "a photo of sksx person smiling, outdoors in a park, sunny day",
    "a photo of sksx person wearing a red scarf, city street",
    "a photo of sksx person reading a book in a library, warm light",
    "an oil painting portrait of sksx person",
    "a photo of sksx person as an astronaut on mars, red desert",
]


def load_arm(arm: str, a, pipe) -> None:
    from safetensors.torch import load_file

    if arm == "base":
        return
    f = a.root / "work" / "adapters" / f"{a.name}-{arm}.safetensors"
    sd = load_file(str(f))
    if arm == "lora":
        from peft import LoraConfig, set_peft_model_state_dict

        man = json.loads(f.with_suffix(".json").read_text())
        pipe.unet.add_adapter(LoraConfig(r=man["rank"], lora_alpha=man["rank"], init_lora_weights="gaussian", target_modules=list(TARGETS)))
        set_peft_model_state_dict(pipe.unet, sd)
    else:
        plated = add_cartridge(pipe.unet)
        for n, m in plated.items():
            m.theta.data = sd[n].to(DEV)


def cmd_generate(a) -> int:
    from diffusers import AutoencoderKL, StableDiffusionXLPipeline
    from PIL import Image

    gen_dir = a.root / "work" / "generated"
    gen_dir.mkdir(parents=True, exist_ok=True)
    seeds = list(range(a.n_seeds))
    PROMPTS = json.loads(Path(a.prompts_json).read_text(encoding="utf-8")) if a.prompts_json else DEFAULT_PROMPTS
    for arm in a.arms:
        vae = AutoencoderKL.from_pretrained(a.vae_dir, torch_dtype=torch.float16)
        pipe = StableDiffusionXLPipeline.from_pretrained(a.model_dir, vae=vae, variant="fp16", torch_dtype=torch.float16).to(DEV)
        pipe.set_progress_bar_config(disable=True)
        load_arm(arm, a, pipe)
        for pi, p in enumerate(PROMPTS):
            for s in seeds:
                f = gen_dir / f"{arm}_p{pi}_s{s}.png"
                if f.exists():
                    continue
                t = time.time()
                im = pipe(p, num_inference_steps=a.infer_steps, guidance_scale=6.0, height=a.gen_res, width=a.gen_res,
                          generator=torch.Generator("cpu").manual_seed(1000 + s)).images[0]
                im.save(f)
                print(f"{arm} p{pi} s{s} {time.time() - t:.0f} s", flush=True)
        del pipe
    T = 256
    sheet = Image.new("RGB", (T * len(PROMPTS) * len(seeds), T * len(a.arms)), "white")
    for r, arm in enumerate(a.arms):
        for pi in range(len(PROMPTS)):
            for s in seeds:
                f = gen_dir / f"{arm}_p{pi}_s{s}.png"
                if f.exists():
                    sheet.paste(Image.open(f).resize((T, T)), ((pi * len(seeds) + s) * T, r * T))
    sheet.save(gen_dir / f"grid_{'_'.join(a.arms)}.jpg", quality=88)
    (gen_dir / "prompts.json").write_text(json.dumps({"rows": a.arms, "columns": [[p, s] for p in PROMPTS for s in seeds]}, indent=1))
    print(f"wrote {gen_dir / ('grid_' + '_'.join(a.arms) + '.jpg')}")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=("train", "generate"))
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--model-dir", type=Path)
    ap.add_argument("--vae-dir", type=Path)
    ap.add_argument("--method", choices=("lora", "cartridge"), default="lora")
    ap.add_argument("--name", default="sample-image")
    ap.add_argument("--steps", type=int, default=1500)
    ap.add_argument("--lr", type=float)
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--res", type=int, default=1024)
    ap.add_argument("--dtype", choices=("fp16", "bf16", "fp32"), default="bf16")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--save-every", type=int, default=500)
    ap.add_argument("--arms", nargs="+", default=["base", "lora", "cartridge"])
    ap.add_argument("--n-seeds", type=int, default=2)
    ap.add_argument("--infer-steps", type=int, default=30)
    ap.add_argument("--gen-res", type=int, default=1024)
    ap.add_argument("--trigger", default=TRIGGER, help="trigger word recorded in the adapter manifest")
    ap.add_argument("--prompts-json", default="", help="JSON list of prompt strings (keep it outside the repo)")
    a = ap.parse_args()
    a.model_dir = a.model_dir or a.root / "models/sdxl"
    a.vae_dir = a.vae_dir or a.root / "models/sdxl-vae-fp16-fix"
    a.lr = a.lr or (1e-4 if a.method == "lora" else 1e-3)
    a.base_sha = None
    return {"train": cmd_train, "generate": cmd_generate}[a.cmd](a)


if __name__ == "__main__":
    raise SystemExit(main())
