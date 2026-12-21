"""Generate the listening set for one arm: base, lora or cartridge.

One process per arm, so adapters never mix on a decoder. Uses the stock
generation handler with the turbo DiT, no language model (thinking and all
CoT switches off), explicit seeds, and identical prompts for every arm.

  base       stock decoder, no adapter
  lora       stock handler.load_lora(<adapter dir>)
  cartridge  plate.Cartridge.load(<plate.safetensors>) installed by pre-hook
             on the same 192 linears; before the set it proves the hook is
             live: zero angles must reproduce base bit for bit at the same
             seed, trained angles must not

Files are written as <prompt id>_seed<n>_<arm>.wav plus a manifest per arm.
The checkpoint folder is listed before and after model init, and the script
fails if anything in it changed.

Example (one line):
  python generate_ab.py --ace-root <ACE-Step clone> --checkpoint-dir <checkpoints> --arm cartridge --adapter <plate.safetensors> --out-dir <generated>
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)


def load_prompts(path: str) -> list:
    """Prompts live in the private folder: a JSON list of {id, caption, bpm, key}."""
    with open(path, encoding="utf-8") as f:
        items = json.load(f)
    return [(it["id"], it["caption"], it.get("bpm"), it.get("key", "")) for it in items]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--ace-root", required=True)
    p.add_argument("--checkpoint-dir", required=True)
    p.add_argument("--config", default="acestep-v15-turbo")
    p.add_argument("--arm", choices=["base", "lora", "cartridge"], required=True)
    p.add_argument("--adapter", default="", help="LoRA adapter dir, or plate.safetensors for the cartridge")
    p.add_argument("--out-dir", required=True)
    p.add_argument("--prompts-json", required=True, help="JSON list of {id, caption, bpm, key}; keep it outside the repo")
    p.add_argument("--seeds", default="11,22")
    p.add_argument("--duration", type=float, default=40.0)
    p.add_argument("--steps", type=int, default=8)
    p.add_argument("--shift", type=float, default=3.0, help="stock API default for turbo")
    p.add_argument("--only", type=int, default=0, help="generate only the first N prompts (debug)")
    p.add_argument("--timesignature", default="4", help="time signature sent with every prompt; pass \"\" for N/A (music trained without one)")
    return p.parse_args()


def tree_state(root: str) -> dict:
    out = {}
    for d, _dirs, files in os.walk(root):
        for f in files:
            fp = os.path.join(d, f)
            st = os.stat(fp)
            out[os.path.relpath(fp, root)] = (st.st_size, st.st_mtime_ns)
    return out


def main() -> int:
    a = parse_args()
    os.environ["ACESTEP_CHECKPOINTS_DIR"] = os.path.abspath(a.checkpoint_dir)
    sys.path.insert(0, os.path.abspath(a.ace_root))
    import soundfile as sf
    import torch
    from acestep.handler import AceStepHandler
    from acestep.inference import GenerationConfig, GenerationParams, generate_music
    from plate import Cartridge

    os.makedirs(a.out_dir, exist_ok=True)
    seeds = [int(s) for s in a.seeds.split(",")]
    all_prompts = load_prompts(a.prompts_json)
    prompts = all_prompts[: a.only] if a.only else all_prompts

    before = tree_state(a.checkpoint_dir)
    t0 = time.time()
    h = AceStepHandler()
    _msg, ok = h.initialize_service(project_root=os.path.abspath(a.ace_root), config_path=a.config, device="cuda",
                                    offload_to_cpu=False, compile_model=False)
    if not ok:
        print("[FAIL] handler init failed")
        return 1
    after = tree_state(a.checkpoint_dir)
    if before != after:
        changed = sorted(set(before.items()) ^ set(after.items()))[:10]
        print(f"[FAIL] checkpoint folder changed during init: {changed}")
        return 1
    print(f"[INFO] handler ready in {time.time() - t0:.1f}s; checkpoint folder unchanged ({len(before)} files)")

    def gen(caption, bpm, key, seed):
        params = GenerationParams(task_type="text2music", thinking=False, use_cot_metas=False, use_cot_caption=False,
                                  use_cot_language=False, caption=caption, lyrics="[Instrumental]", instrumental=True,
                                  bpm=bpm, keyscale=key, timesignature=a.timesignature, vocal_language="unknown",
                                  duration=a.duration, inference_steps=a.steps, guidance_scale=1.0, shift=a.shift, seed=seed)
        config = GenerationConfig(batch_size=1, use_random_seed=False, seeds=[seed], audio_format="wav")
        res = generate_music(h, None, params=params, config=config, save_dir=None)
        if not res.success or not res.audios or res.audios[0].get("tensor") is None:
            raise RuntimeError("generation failed")
        au = res.audios[0]
        return au["tensor"].float().cpu(), int(au.get("sample_rate", 48000))

    checks = {}
    cart = None
    if a.arm == "lora":
        msg = h.load_lora(a.adapter)
        if not getattr(h, "lora_loaded", False):
            print("[FAIL] stock load_lora did not load the adapter")
            return 1
        print(f"[INFO] LoRA loaded through the stock handler (scale {h.lora_scale})")
    elif a.arm == "cartridge":
        trained = Cartridge.load(a.adapter)
        cap, bpm, key = prompts[0][1], prompts[0][2], prompts[0][3]
        ref1, _ = gen(cap, bpm, key, seeds[0])
        ref2, _ = gen(cap, bpm, key, seeds[0])
        cart = Cartridge([(n, trained.widths[n]) for n in trained.names], trained.strides).to("cuda")
        n = cart.install(h.model.decoder)
        zero, _ = gen(cap, bpm, key, seeds[0])
        z_calls = cart.calls
        with torch.no_grad():
            for dst, src in zip(cart.theta, trained.theta):
                dst.copy_(src.to(dst.device))
        live, _ = gen(cap, bpm, key, seeds[0])
        checks = {
            "hooked_linears": n,
            "base_repeat_bit_identical": bool(torch.equal(ref1, ref2)),
            "zero_angles_bit_identical_to_base": bool(torch.equal(ref1, zero)),
            "zero_angles_max_abs_diff": float((ref1 - zero).abs().max()),
            "hook_calls_zero_run": z_calls,
            "trained_differs_from_base": not bool(torch.equal(ref1, live)),
            "trained_max_abs_diff": float((ref1 - live).abs().max()),
        }
        print(f"[CHECK] {json.dumps(checks)}")
        if n != 192 or z_calls == 0 or not checks["trained_differs_from_base"]:
            print("[FAIL] plate is not live in the generation path")
            return 1

    manifest = {"arm": a.arm, "adapter": os.path.basename(a.adapter.rstrip("/\\")) if a.adapter else "", "seeds": seeds,
                "duration": a.duration, "steps": a.steps, "shift": a.shift, "checks": checks, "files": []}
    for pid, cap, bpm, key in prompts:
        for s in seeds:
            t1 = time.time()
            wav, sr = gen(cap, bpm, key, s)
            name = f"{pid}_seed{s}_{a.arm}.wav"
            sf.write(os.path.join(a.out_dir, name), wav.numpy().T, sr, subtype="PCM_24")
            manifest["files"].append({"file": name, "prompt": cap, "seed": s, "seconds": round(time.time() - t1, 1),
                                      "rms": float(wav.pow(2).mean().sqrt())})
            print(f"[GEN] {name} ({time.time() - t1:.1f}s)", flush=True)
    if cart is not None:
        manifest["hook_calls_total"] = cart.calls
    with open(os.path.join(a.out_dir, f"manifest_{a.arm}.json"), "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=1)
    print(f"[DONE] {len(manifest['files'])} files for arm {a.arm} in {a.out_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
