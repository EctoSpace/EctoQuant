"""ComfyUI node: apply an EctoQuant Butterfly plate (.safetensors) to an SDXL model with zero base weight mutation.

The node returns a clone of the MODEL that carries an APPLY_MODEL wrapper. The wrapper registers the plate's forward
pre-hooks on the UNet's attention projections for the duration of each model call and removes them afterwards, so
the input MODEL (for example the Base branch of a Base vs Plate workflow) runs untouched.
"""

from __future__ import annotations

import logging
import os

import comfy.patcher_extension
import comfy.utils
import folder_paths

from .plate_core import Plate

FOLDER = "plates"
WRAPPER_KEY = "ectoquant_plate"

if FOLDER not in folder_paths.folder_names_and_paths:
    folder_paths.folder_names_and_paths[FOLDER] = ([os.path.join(folder_paths.models_dir, FOLDER)], {".safetensors"})


def diffusers_to_comfy(model) -> dict[str, str]:
    """Module names of the diffusers SDXL UNet mapped to ComfyUI's UNet (down_blocks.1... to input_blocks.4...)."""
    key_map = comfy.utils.unet_to_diffusers(model.model.model_config.unet_config)
    return {k[: -len(".weight")]: v[: -len(".weight")] for k, v in key_map.items() if k.endswith(".weight")}


def apply_plate(model, path: str, strength: float = 1.0):
    """Return a clone of model with the plate at path attached. The input model is left as it was."""
    plate = Plate.load(path, strength).remap(diffusers_to_comfy(model))
    n = plate.check(model.get_model_object("diffusion_model"))
    patched = model.clone()
    patched.add_wrapper_with_key(comfy.patcher_extension.WrappersMP.APPLY_MODEL, WRAPPER_KEY, plate.apply_model_wrapper)
    logging.info(f"[EctoQuant] plate {os.path.basename(path)}: {n} linears, {plate.num_params():,} angles, strength {strength}")
    return patched, plate


class EctoQuantPlate:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "model": ("MODEL", {"tooltip": "SDXL base 1.0 model (the base the plate was trained on)."}),
                "plate_name": (folder_paths.get_filename_list(FOLDER), {"tooltip": "A .safetensors plate in models/plates."}),
                "strength": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 2.0, "step": 0.05, "tooltip": "Scales every rotation angle. 0 is the base model, 1 is the plate as trained."}),
            }
        }

    RETURN_TYPES = ("MODEL",)
    FUNCTION = "apply"
    CATEGORY = "loaders/EctoQuant"
    DESCRIPTION = "Applies an EctoQuant Butterfly plate to SDXL through forward pre-hooks. No base weight is changed."

    def apply(self, model, plate_name: str, strength: float):
        if strength == 0:
            return (model,)
        patched, _ = apply_plate(model, folder_paths.get_full_path_or_raise(FOLDER, plate_name), strength)
        return (patched,)


NODE_CLASS_MAPPINGS = {"EctoQuantPlate": EctoQuantPlate}
NODE_DISPLAY_NAME_MAPPINGS = {"EctoQuantPlate": "EctoQuant Plate (SDXL)"}
