#!/usr/bin/env python3
# /// script
# requires-python = ">=3.11,<3.13"
# dependencies = [
#     "torch==2.7.1+cu128; sys_platform == 'win32'",
#     "torchaudio==2.7.1+cu128; sys_platform == 'win32'",
#     "torchvision==0.22.1+cu128; sys_platform == 'win32'",
#     "torch==2.10.0+cu128; sys_platform == 'linux' and platform_machine == 'x86_64'",
#     "torchaudio==2.10.0+cu128; sys_platform == 'linux' and platform_machine == 'x86_64'",
#     "torchvision==0.25.0+cu128; sys_platform == 'linux' and platform_machine == 'x86_64'",
#     "transformers==4.57.6",
#     "diffusers==0.37.1",
#     "accelerate==1.12.0",
#     "safetensors==0.7.0",
#     "soundfile==0.13.1",
#     "loguru==0.7.3",
#     "einops==0.8.2",
#     "numba==0.63.1",
#     "scipy==1.17.0",
#     "vector-quantize-pytorch==1.27.20",
#     "torchcodec==0.10.0",
#     "torchao==0.16.0",
#     "diskcache==5.6.3",
#     "toml==0.10.2",
#     "modelscope==1.34.0",
#     "huggingface-hub==0.36.0",
#     "peft==0.18.1",
#     "pytorch-wavelets==1.3.0",
#     "pywavelets==1.9.0",
#     "matplotlib==3.10.8",
#     "setuptools<72",
# ]
# [tool.uv.sources]
# torch = { index = "pytorch-cu128" }
# torchaudio = { index = "pytorch-cu128" }
# torchvision = { index = "pytorch-cu128" }
# [[tool.uv.index]]
# name = "pytorch-cu128"
# url = "https://download.pytorch.org/whl/cu128"
# explicit = true
# ///
"""Generate one track with ACE-Step 1.5 turbo, with or without the EctoQuant CC0 piano plate.

The plate rotates the input of 192 frozen attention linears in the DiT decoder through forward pre-hooks.
No ACE-Step file is changed and no weight is written. Needs an NVIDIA GPU and a clone of ACE-Step 1.5
(github.com/ace-step/ACE-Step-1.5); uv builds the Python environment from the header above. One line each:

  uv run infer.py --ace-root PATH_TO_ACE_STEP --checkpoint-dir PATH_TO_CHECKPOINTS --prompt "pdpianox, solo piano, slow and gentle nocturne, instrumental" --seed 11 --out plate.wav
  uv run infer.py --ace-root PATH_TO_ACE_STEP --checkpoint-dir PATH_TO_CHECKPOINTS --prompt "pdpianox, solo piano, slow and gentle nocturne, instrumental" --seed 11 --out base.wav --no-plate
  uv run infer.py --ace-root PATH_TO_ACE_STEP --checkpoint-dir PATH_TO_CHECKPOINTS --prompt "pdpianox, solo piano, slow and gentle nocturne, instrumental" --seed 11 --out half.wav --strength 0.5
"""

import argparse
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
TARGETS = ("q_proj", "k_proj", "v_proj", "o_proj")


def butterfly(x, theta, strides):
    """FORMAT_SPEC section 6: stage stride t views x as [d/(2t), 2, t]; a' = c a - s b, b' = s a + c b, in float32."""
    import torch

    d = x.shape[-1]
    lead = x.shape[:-1]
    x = x.float()
    for k, t in enumerate(strides):
        v = x.reshape(*lead, d // (2 * t), 2, t)
        a = v[..., 0, :]
        b = v[..., 1, :]
        th = theta[k].float().reshape(d // (2 * t), t)
        c = torch.cos(th)
        s = torch.sin(th)
        x = torch.stack([c * a - s * b, s * a + c * b], dim=-2).reshape(*lead, d)
    return x


class Plate:
    """Float32 angles [S, in/2] per target linear, applied to the linear's input by a forward pre-hook."""

    def __init__(self, path, device, strength=1.0):
        from safetensors import safe_open

        with safe_open(path, framework="pt") as f:
            meta = f.metadata()
            self.names = json.loads(meta["names"])
            self.strides = tuple(int(t) for t in json.loads(meta["strides"]))
            self.theta = {n: f.get_tensor(f"{n}.theta").float().to(device) * float(strength) for n in self.names}
        self.calls = 0

    def num_params(self):
        return sum(t.numel() for t in self.theta.values())

    def install(self, root):
        import torch.nn as nn

        found = {n: m for n, m in root.named_modules() if isinstance(m, nn.Linear) and n.rsplit(".", 1)[-1] in TARGETS}
        if sorted(found) != sorted(self.names):
            raise RuntimeError(f"target mismatch: {len(found)} linears in the decoder, {len(self.names)} in the plate")
        for n in self.names:
            if found[n].in_features != self.theta[n].shape[1] * 2:
                raise RuntimeError(f"{n}: in_features {found[n].in_features} does not match the plate")
            found[n].register_forward_pre_hook(self._hook(self.theta[n]), with_kwargs=True)
        return len(self.names)

    def _hook(self, theta):
        def hook(mod, args, kwargs):
            self.calls += 1
            if args:
                x = args[0]
                return (butterfly(x, theta.to(x.device), self.strides).to(x.dtype),) + tuple(args[1:]), kwargs
            x = kwargs["input"]
            kwargs = dict(kwargs)
            kwargs["input"] = butterfly(x, theta.to(x.device), self.strides).to(x.dtype)
            return args, kwargs

        return hook


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--ace-root", required=True, help="a clone of github.com/ace-step/ACE-Step-1.5")
    p.add_argument("--checkpoint-dir", default="", help="folder holding acestep-v15-turbo/ (default: ACE_ROOT/checkpoints)")
    p.add_argument("--plate", default=os.path.join(HERE, "plate.safetensors"))
    p.add_argument("--no-plate", action="store_true", help="render the base model only, for an A/B")
    p.add_argument("--strength", type=float, default=1.0, help="multiply every plate angle by this (0 is the base model, 1 the plate as trained)")
    p.add_argument("--prompt", required=True)
    p.add_argument("--key", default="", help="optional key, for example \"C minor\"")
    p.add_argument("--seed", type=int, default=11)
    p.add_argument("--duration", type=float, default=40.0)
    p.add_argument("--steps", type=int, default=8)
    p.add_argument("--shift", type=float, default=3.0)
    p.add_argument("--out", default="out.wav")
    a = p.parse_args()

    ace = os.path.abspath(a.ace_root)
    os.environ["ACESTEP_CHECKPOINTS_DIR"] = os.path.abspath(a.checkpoint_dir or os.path.join(ace, "checkpoints"))
    sys.path.insert(0, ace)
    import soundfile as sf
    from acestep.handler import AceStepHandler
    from acestep.inference import GenerationConfig, GenerationParams, generate_music

    h = AceStepHandler()
    _msg, ok = h.initialize_service(project_root=ace, config_path="acestep-v15-turbo", device="cuda", offload_to_cpu=False, compile_model=False)
    if not ok:
        print("[FAIL] ACE-Step handler did not start")
        return 1
    plate = None
    if not a.no_plate:
        plate = Plate(a.plate, "cuda", a.strength)
        n = plate.install(h.model.decoder)
        if n != 192:
            print(f"[FAIL] plate hooked {n} linears, expected 192 (ACE-Step version mismatch?)")
            return 1
        print(f"[INFO] plate hooked {n} linears, {plate.num_params():,} angles, strength {a.strength:g}")

    params = GenerationParams(task_type="text2music", thinking=False, use_cot_metas=False, use_cot_caption=False, use_cot_language=False, caption=a.prompt, lyrics="[Instrumental]", instrumental=True, bpm=None, keyscale=a.key, timesignature="", vocal_language="unknown", duration=a.duration, inference_steps=a.steps, guidance_scale=1.0, shift=a.shift, seed=a.seed)
    config = GenerationConfig(batch_size=1, use_random_seed=False, seeds=[a.seed], audio_format="wav")
    res = generate_music(h, None, params=params, config=config, save_dir=None)
    if not res.success or not res.audios or res.audios[0].get("tensor") is None:
        print("[FAIL] generation failed")
        return 1
    au = res.audios[0]
    sf.write(a.out, au["tensor"].float().cpu().numpy().T, int(au.get("sample_rate", 48000)), subtype="PCM_24")
    if plate is not None:
        print(f"[INFO] plate hook calls: {plate.calls}")
    print(f"[DONE] {a.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
