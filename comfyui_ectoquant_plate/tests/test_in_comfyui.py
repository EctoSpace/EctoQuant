"""Integration test inside a real ComfyUI: load the node from this folder (no install into custom_nodes, no server), check
the sample workflow against ComfyUI's node definitions, then sample SDXL Base, Plate and Base again through ComfyUI's own
KSampler path and check that the plate changes the image while the base model, its weights and its hooks stay untouched.

Run with ComfyUI's Python, one line (the diffusers SDXL folder holds unet/, text_encoder/, text_encoder_2/):
  python -B comfyui_ectoquant_plate/tests/test_in_comfyui.py --comfy-root PATH_TO_COMFYUI --sdxl PATH_TO_SDXL_DIFFUSERS_FOLDER --vae PATH_TO_VAE_SAFETENSORS --out-dir out
"""

from __future__ import annotations

import argparse
import json
import os
import sys

PKG = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REPO = os.path.dirname(PKG)
FAILS: list[str] = []


def check(name: str, ok: bool, detail: str = "") -> None:
    print(f"[{'PASS' if ok else 'FAIL'}] {name} {detail}".rstrip(), flush=True)
    if not ok:
        FAILS.append(name)


def weight_checksum(module) -> int:
    import torch

    total = 0
    with torch.no_grad():
        for i, t in enumerate(list(module.parameters()) + list(module.buffers())):
            bits = {1: torch.uint8, 2: torch.int16, 4: torch.int32, 8: torch.int64}[t.element_size()]
            total += (i + 1) * int(t.detach().reshape(-1).view(bits).to(torch.int64).sum().item())
    return total


def hook_count(module) -> int:
    return sum(len(m._forward_pre_hooks) for m in module.modules())


def check_workflow(nodes_mod) -> None:
    """Every node type exists, links agree with node inputs and outputs, widget values fit the node definitions."""
    wf = json.load(open(os.path.join(PKG, "example_workflow.json"), encoding="utf-8"))
    by_id = {n["id"]: n for n in wf["nodes"]}
    ok_types = all(n["type"] in nodes_mod.NODE_CLASS_MAPPINGS for n in wf["nodes"])
    check("workflow: every node type is registered", ok_types, str(sorted({n["type"] for n in wf["nodes"]})))
    bad = []
    for lid, src, sslot, dst, dslot, typ in wf["links"]:
        out = by_id[src]["outputs"][sslot]
        inp = by_id[dst]["inputs"][dslot]
        if lid not in out["links"] or inp["link"] != lid or out["type"] != typ or inp["type"] != typ:
            bad.append(lid)
        ret = nodes_mod.NODE_CLASS_MAPPINGS[by_id[src]["type"]].RETURN_TYPES
        if ret[sslot] != typ:
            bad.append(lid)
    check("workflow: links match both ends and the node RETURN_TYPES", not bad and wf["last_link_id"] == len(wf["links"]), f"bad links {bad}" if bad else "")
    bad = []
    for n in wf["nodes"]:
        req = nodes_mod.NODE_CLASS_MAPPINGS[n["type"]].INPUT_TYPES()["required"]
        linked = {i["name"] for i in n["inputs"]}
        widgets = [(k, v) for k, v in req.items() if k not in linked]
        values = list(n["widgets_values"])
        if n["type"] == "KSampler":
            values.pop(1)  # the frontend's control_after_generate entry that follows seed
        if len(values) != len(widgets):
            bad.append(f"{n['id']} {n['type']}: {len(values)} values for {len(widgets)} widgets")
            continue
        for (k, spec), v in zip(widgets, values):
            kind = spec[0]
            if isinstance(kind, list):
                if n["type"] not in ("CheckpointLoaderSimple", "EctoQuantPlate") and v not in kind:
                    bad.append(f"{n['id']}.{k}={v!r} not in its list")
            elif kind in ("INT", "FLOAT"):
                o = spec[1] if len(spec) > 1 else {}
                if not isinstance(v, (int, float)) or v < o.get("min", -1e30) or v > o.get("max", 1e30):
                    bad.append(f"{n['id']}.{k}={v!r} out of range")
    check("workflow: widget values fit the node definitions", not bad, "; ".join(bad))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--comfy-root", required=True, help="the ComfyUI folder that holds main.py")
    ap.add_argument("--sdxl", required=True, help="diffusers SDXL base folder (unet/, text_encoder/, text_encoder_2/)")
    ap.add_argument("--vae", required=True, help="SDXL VAE .safetensors (for example sdxl-vae-fp16-fix)")
    ap.add_argument("--plate", default=os.path.join(REPO, "demos", "image", "plate.safetensors"))
    ap.add_argument("--prompt", default="pdstillx, a still life oil painting of lemons, a silver cup and a pewter plate on a table")
    ap.add_argument("--seed", type=int, default=1000)
    ap.add_argument("--steps", type=int, default=30)
    ap.add_argument("--size", type=int, default=1024)
    ap.add_argument("--out-dir", default="comfy_test_out")
    a = ap.parse_args()

    sys.path.insert(0, os.path.abspath(a.comfy_root))
    sys.path.insert(0, REPO)
    import numpy as np
    import torch
    from PIL import Image

    import comfy.sd
    import comfy.utils
    import folder_paths
    import nodes

    import comfyui_ectoquant_plate
    from comfyui_ectoquant_plate.nodes import FOLDER, apply_plate

    import asyncio
    loaded = asyncio.run(nodes.load_custom_node(os.path.join(REPO, "comfyui_ectoquant_plate")))  # the same loader ComfyUI runs for custom_nodes at startup
    check("ComfyUI load_custom_node loads the folder", loaded is True and "EctoQuantPlate" in nodes.NODE_CLASS_MAPPINGS and nodes.NODE_DISPLAY_NAME_MAPPINGS.get("EctoQuantPlate") == comfyui_ectoquant_plate.NODE_DISPLAY_NAME_MAPPINGS["EctoQuantPlate"])
    folder_paths.add_model_folder_path(FOLDER, os.path.dirname(os.path.abspath(a.plate)))
    name = os.path.basename(a.plate)
    node = nodes.NODE_CLASS_MAPPINGS["EctoQuantPlate"]
    check("node registered and lists the plate", name in node.INPUT_TYPES()["required"]["plate_name"][0])
    check_workflow(nodes)

    sd = os.path.abspath(a.sdxl)
    unet_file = os.path.join(sd, "unet", "diffusion_pytorch_model.fp16.safetensors")
    if not os.path.exists(unet_file):
        unet_file = os.path.join(sd, "unet", "diffusion_pytorch_model.safetensors")
    model = comfy.sd.load_diffusion_model(unet_file)
    te = [next(os.path.join(sd, d, f) for f in ("model.fp16.safetensors", "model.safetensors") if os.path.exists(os.path.join(sd, d, f))) for d in ("text_encoder", "text_encoder_2")]
    clip = comfy.sd.load_clip(ckpt_paths=te, clip_type=comfy.sd.CLIPType.STABLE_DIFFUSION)
    vae = comfy.sd.VAE(sd=comfy.utils.load_torch_file(a.vae))
    unet = model.get_model_object("diffusion_model")
    print(f"[INFO] ComfyUI model {type(model.model).__name__}, UNet {type(unet).__name__}", flush=True)

    (same,) = node().apply(model, name, 0.0)
    check("strength 0 returns the input model", same is model)
    (plated,) = node().apply(model, name, 1.0)
    _, plate = apply_plate(model, a.plate, 1.0)  # a second handle, only to count hook calls
    counting = model.clone()
    import comfy.patcher_extension

    counting.add_wrapper_with_key(comfy.patcher_extension.WrappersMP.APPLY_MODEL, "ectoquant_plate", plate.apply_model_wrapper)
    check("plated clone is a new ModelPatcher, input keeps no wrapper", plated is not model and not model.wrappers.get("apply_model"))

    pos = nodes.CLIPTextEncode().encode(clip, a.prompt)[0]
    neg = nodes.CLIPTextEncode().encode(clip, "")[0]
    latent = nodes.EmptyLatentImage().generate(a.size, a.size, 1)[0]

    def run(m, tag):
        out = nodes.common_ksampler(m, a.seed, a.steps, 6.0, "euler", "normal", pos, neg, latent)[0]["samples"]
        img = vae.decode(out)
        arr = (img[0].detach().float().clamp(0, 1).cpu().numpy() * 255).round().astype(np.uint8)
        os.makedirs(a.out_dir, exist_ok=True)
        Image.fromarray(arr).save(os.path.join(a.out_dir, f"{tag}.png"))
        print(f"[INFO] {tag} sampled", flush=True)
        return out.detach().float().cpu(), arr

    before = weight_checksum(unet)
    base0, _ = run(model, "comfy_base_warmup")  # measured: the first sample after load differs from the second even with no plate (cause not identified), so compare later runs
    base1, img_b1 = run(model, "comfy_base")
    print(f"[INFO] warm-up base vs second base, no plate in between: {'identical' if torch.equal(base0, base1) else 'max diff %.3g' % float((base0 - base1).abs().max())}", flush=True)
    check("no hooks on the UNet after the base run", hook_count(unet) == 0)
    plat, img_p = run(plated, "comfy_plate")
    check("no hooks on the UNet after the plate run", hook_count(unet) == 0)
    base2, img_b2 = run(model, "comfy_base_again")
    _, img_c = run(counting, "comfy_plate_counted")
    after = weight_checksum(unet)

    check("base latent identical before and after a plated run", torch.equal(base1, base2), f"max diff {float((base1 - base2).abs().max()):.3g}")
    diff = float((plat - base1).abs().mean())
    check("plate changes the latent", diff > 1e-2, f"mean abs diff {diff:.4f}")
    check("plate is deterministic (node clone and counted clone agree)", np.array_equal(img_p, img_c))
    calls_ok = plate.calls >= 560 * a.steps and plate.calls % 560 == 0
    check("every one of the 560 hooks ran on every model call", calls_ok, f"{plate.calls} calls = 560 x {plate.calls / 560:g}")
    check("UNet weights unchanged", before == after)
    check("no hooks left anywhere", hook_count(unet) == 0)
    Image.fromarray(np.concatenate([img_b1, img_p], axis=1)).save(os.path.join(a.out_dir, "comfy_compare.png"))
    print(f"[{'DONE' if not FAILS else 'FAILED'}] {len(FAILS)} failures, images in {a.out_dir}")
    return 1 if FAILS else 0


if __name__ == "__main__":
    sys.exit(main())
