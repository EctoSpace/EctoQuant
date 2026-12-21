"""Which engine runs a model: Qwen3.5 (config model_type qwen3_5) on the native runner (engine_cuda.py: CUDA on
Windows, Metal on macOS), every other model on the MLX runner (engine.py). ectoquant chat and ectoquant serve open models through here."""

from __future__ import annotations

import json
from pathlib import Path

from . import engine_cuda


def kind_of(model_path) -> str | None:
    """The model_type in a model's config.json, or None when it cannot be read."""
    from .models import side_of

    try:
        return json.loads((side_of(Path(model_path)) / "config.json").read_text(encoding="utf-8")).get("model_type")
    except (OSError, ValueError):
        return None


def open_engine(model_path, default_effort: str = "off", log=print):
    if kind_of(model_path) in engine_cuda.RUNS:
        return engine_cuda.CudaEngine(model_path, default_effort=default_effort, log=log)
    from .engine import Engine

    return Engine(model_path, default_effort=default_effort, log=log)
