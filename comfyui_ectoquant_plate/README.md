# EctoQuant Plate for ComfyUI

1. Copy this `comfyui_ectoquant_plate` folder into `ComfyUI/custom_nodes/` and restart ComfyUI (it needs only what ComfyUI already has).
2. Put a plate, for example `demos/image/plate.safetensors` (3.06 MiB), into `ComfyUI/models/plates/`.
3. Drag `example_workflow.json` onto the canvas, pick the SDXL base 1.0 checkpoint, keep `pdstillx` at the start of the prompt and press Run: you get a Base and a Plate image from the same seed, and the base weights are never changed.
