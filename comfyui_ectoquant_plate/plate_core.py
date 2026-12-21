"""EctoQuant Butterfly plate: load the angles of a .safetensors plate and rotate the input of each target linear with a
forward pre-hook (spec/FORMAT_SPEC.md section 6). Pure PyTorch; nothing here imports ComfyUI, so it is unit-testable.

A plate holds one float32 tensor [stages, in_features / 2] per linear, keyed by the linear's module path. The hooks
exist only while a wrapped call runs, so the base model shared by other workflow branches never sees them, and no
weight is ever written.
"""

from __future__ import annotations

import json

import torch
import torch.nn as nn


def plate_strides(n: int) -> list[int]:
    """Stage strides for a layer of input width n: [t, 1], t = 64 or the largest power of two dividing n / 2."""
    t = 64
    while (n // 2) % t:
        t //= 2
    return [t, 1]


def butterfly(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, strides: list[int]) -> torch.Tensor:
    """Stage stride t views x as [n / (2t), 2, t]; a' = c a - s b, b' = s a + c b. x is float32."""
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


class PlateLayer:
    """The angles of one linear, with cos and sin cached per device."""

    def __init__(self, theta: torch.Tensor, strides: list[int] | None) -> None:
        self.theta = theta.float().cpu()
        self.in_features = self.theta.shape[-1] * 2
        self.strides = list(strides) if strides else plate_strides(self.in_features)
        if len(self.strides) != self.theta.shape[0]:
            raise ValueError(f"{self.theta.shape[0]} angle stages but {len(self.strides)} strides")
        self._trig: dict[torch.device, tuple[torch.Tensor, torch.Tensor]] = {}

    def trig(self, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
        if device not in self._trig:
            th = self.theta.to(device)
            self._trig[device] = (torch.cos(th), torch.sin(th))
        return self._trig[device]

    def rotate(self, x: torch.Tensor) -> torch.Tensor:
        cos, sin = self.trig(x.device)
        return butterfly(x.float(), cos, sin, self.strides).to(x.dtype)


class Plate:
    """A set of PlateLayer keyed by the module path they attach to."""

    def __init__(self, layers: dict[str, PlateLayer], source: str = "") -> None:
        self.layers = layers
        self.source = source
        self.calls = 0

    @classmethod
    def load(cls, path: str, strength: float = 1.0) -> "Plate":
        from safetensors import safe_open

        with safe_open(path, framework="pt") as f:
            meta = f.metadata() or {}
            strides = json.loads(meta["strides"]) if "strides" in meta else None
            layers = {k: PlateLayer(f.get_tensor(k).float() * float(strength), strides) for k in f.keys()}
        if not layers:
            raise ValueError(f"{path}: no tensors in the plate")
        return cls(layers, path)

    def num_params(self) -> int:
        return sum(layer.theta.numel() for layer in self.layers.values())

    def remap(self, name_map: dict[str, str]) -> "Plate":
        """Rename layers through name_map (for example diffusers names to ComfyUI names); names not in it are kept."""
        out = Plate({name_map.get(k, k): v for k, v in self.layers.items()}, self.source)
        if len(out.layers) != len(self.layers):
            raise ValueError("two plate layers map to the same module")
        return out

    def check(self, root: nn.Module) -> int:
        """Every layer must be an nn.Linear of root with the matching input width. Returns the layer count."""
        bad = []
        for name, layer in self.layers.items():
            try:
                mod = root.get_submodule(name)
            except AttributeError:
                bad.append(f"{name}: not in the model")
                continue
            if not isinstance(mod, nn.Linear):
                bad.append(f"{name}: {type(mod).__name__}, not a Linear")
            elif mod.in_features != layer.in_features:
                bad.append(f"{name}: in_features {mod.in_features}, plate {layer.in_features}")
        if bad:
            raise ValueError(f"plate does not fit this model ({len(bad)} of {len(self.layers)} layers), first: {bad[0]}. Use the SDXL base model the plate was trained on.")
        return len(self.layers)

    def _hook(self, layer: PlateLayer):
        def hook(mod, args, kwargs):
            self.calls += 1
            if args:
                return (layer.rotate(args[0]),) + tuple(args[1:]), kwargs
            kwargs = dict(kwargs)
            kwargs["input"] = layer.rotate(kwargs["input"])
            return args, kwargs

        return hook

    def install(self, root: nn.Module) -> list:
        """Register one forward pre-hook per layer; returns the handles (call .remove() on each)."""
        handles = []
        try:
            for name, layer in self.layers.items():
                handles.append(root.get_submodule(name).register_forward_pre_hook(self._hook(layer), with_kwargs=True))
        except Exception:
            for h in handles:
                h.remove()
            raise
        return handles

    def apply_model_wrapper(self, executor, *args, **kwargs):
        """ComfyUI APPLY_MODEL wrapper: hooks on for this one model call, off again afterwards (even on error)."""
        handles = self.install(executor.class_obj.diffusion_model)
        try:
            return executor(*args, **kwargs)
        finally:
            for h in handles:
                h.remove()
