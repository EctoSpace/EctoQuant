"""Render one seed with a plate at several strengths, and with other plate files, from one loaded model.

Strength s multiplies every trained angle by s before the render: s = 0 is the stock decoder (exact identity,
so it must equal a base render bit for bit), s = 1 is the plate as trained. The model loads once; the hooks
are installed once and only the angles change between renders, so every render uses identical weights,
prompts, seed, steps and shift. Settings match generate_ab.py and demos/audio/infer.py.

  --plate        plate.safetensors swept over --strengths
  --extra        label=path pairs rendered at strength 1 (checkpoints, a retrained plate)
  --base-ref     optional folder of <id>_seed<n>_base.wav; the s = 0 render is compared to it byte for byte

Files are written as <id>_seed<n>_<label>.wav into --out-dir, with a manifest.json listing angles per render.

Example (one line):
  python sweep_plate.py --ace-root <ACE-Step clone> --checkpoint-dir <checkpoints> --prompts-json <prompts.json> --ids p7,p8,p9 --plate <plate.safetensors> --strengths 0,0.15,0.3,0.5,0.75,1 --out-dir <sweep>
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--ace-root", required=True)
    p.add_argument("--checkpoint-dir", required=True)
    p.add_argument("--config", default="acestep-v15-turbo")
    p.add_argument("--prompts-json", required=True, help="JSON list of {id, caption, bpm, key}; keep it outside the repo")
    p.add_argument("--ids", required=True, help="comma separated prompt ids, for example p7,p8,p9")
    p.add_argument("--seed", type=int, default=11)
    p.add_argument("--plate", required=True)
    p.add_argument("--strengths", default="0,0.15,0.3,0.5,0.75,1")
    p.add_argument("--extra", nargs="*", default=[], help="label=path plates rendered at strength 1")
    p.add_argument("--base-ref", default="", help="folder of <id>_seed<n>_base.wav to compare the s = 0 render with")
    p.add_argument("--out-dir", required=True)
    p.add_argument("--duration", type=float, default=40.0)
    p.add_argument("--steps", type=int, default=8)
    p.add_argument("--shift", type=float, default=3.0)
    return p.parse_args()


def label_for(s: float) -> str:
    return f"s{int(round(s * 100)):03d}"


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
    with open(a.prompts_json, encoding="utf-8") as f:
        prompts = {it["id"]: it for it in json.load(f)}
    ids = [i.strip() for i in a.ids.split(",") if i.strip()]
    missing = [i for i in ids if i not in prompts]
    if missing:
        print(f"[FAIL] prompt ids not in {os.path.basename(a.prompts_json)}: {missing}")
        return 1

    h = AceStepHandler()
    _msg, ok = h.initialize_service(project_root=os.path.abspath(a.ace_root), config_path=a.config, device="cuda",
                                    offload_to_cpu=False, compile_model=False)
    if not ok:
        print("[FAIL] handler init failed")
        return 1

    trained = Cartridge.load(a.plate)
    cart = Cartridge([(n, trained.widths[n]) for n in trained.names], trained.strides).to("cuda")
    n = cart.install(h.model.decoder)
    if n != 192:
        print(f"[FAIL] plate hooked {n} linears, expected 192")
        return 1

    def set_angles(src: Cartridge, s: float) -> dict:
        by_name = dict(zip(src.names, src.theta))
        if sorted(by_name) != sorted(cart.names) or tuple(src.strides) != tuple(cart.strides):
            raise RuntimeError("plate names or strides differ from the installed plate")
        with torch.no_grad():
            for name, dst in zip(cart.names, cart.theta):
                dst.copy_(by_name[name].detach().to(dst.device) * s)
        ang = torch.cat([p.detach().abs().flatten() for p in cart.theta])
        return {"theta_abs_mean": float(ang.mean()), "theta_abs_max": float(ang.max())}

    def gen(it: dict):
        params = GenerationParams(task_type="text2music", thinking=False, use_cot_metas=False, use_cot_caption=False,
                                  use_cot_language=False, caption=it["caption"], lyrics="[Instrumental]", instrumental=True,
                                  bpm=it.get("bpm"), keyscale=it.get("key", ""), timesignature="", vocal_language="unknown",
                                  duration=a.duration, inference_steps=a.steps, guidance_scale=1.0, shift=a.shift, seed=a.seed)
        config = GenerationConfig(batch_size=1, use_random_seed=False, seeds=[a.seed], audio_format="wav")
        res = generate_music(h, None, params=params, config=config, save_dir=None)
        if not res.success or not res.audios or res.audios[0].get("tensor") is None:
            raise RuntimeError("generation failed")
        au = res.audios[0]
        return au["tensor"].float().cpu(), int(au.get("sample_rate", 48000))

    runs = [(label_for(float(s)), trained, float(s)) for s in a.strengths.split(",") if s.strip()]
    for spec in a.extra:
        label, path = spec.split("=", 1)
        runs.append((label, Cartridge.load(path), 1.0))

    manifest = {"seed": a.seed, "duration": a.duration, "steps": a.steps, "shift": a.shift,
                "plate": os.path.basename(a.plate), "renders": []}
    for label, src, s in runs:
        stats = set_angles(src, s)
        for pid in ids:
            t0 = time.time()
            calls0 = cart.calls
            wav, sr = gen(prompts[pid])
            name = f"{pid}_seed{a.seed}_{label}.wav"
            path = os.path.join(a.out_dir, name)
            sf.write(path, wav.numpy().T, sr, subtype="PCM_24")
            row = {"file": name, "label": label, "strength": s, "hook_calls": cart.calls - calls0,
                   "seconds": round(time.time() - t0, 1), **stats}
            if s == 0.0 and a.base_ref:
                ref = os.path.join(a.base_ref, f"{pid}_seed{a.seed}_base.wav")
                if os.path.exists(ref):
                    with open(ref, "rb") as f1, open(path, "rb") as f2:
                        row["identical_to_base_ref"] = f1.read() == f2.read()
            manifest["renders"].append(row)
            print(f"[GEN] {json.dumps(row)}", flush=True)
            if row["hook_calls"] == 0:
                print("[FAIL] the plate hooks did not run")
                return 1
            if row.get("identical_to_base_ref") is False:
                print("[FAIL] strength 0 differs from the base reference render")
                return 1
    with open(os.path.join(a.out_dir, "manifest.json"), "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=1)
    print(f"[DONE] {len(manifest['renders'])} renders in {a.out_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
