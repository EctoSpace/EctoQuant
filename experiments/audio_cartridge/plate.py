"""Butterfly cartridge plate for torch linears (FORMAT_SPEC section 6).

Pure rotation, angles only, no scale. For one stage with stride t the input
vector of width d is viewed as [d/(2t), 2, t]; a = [:, 0, :], b = [:, 1, :];
pair p = g*t + u uses theta[k][p]:

    a' = cos * a - sin * b
    b' = sin * a + cos * b

Stages run in order, cos and sin in float32. The plate rotates the input of a
frozen linear, so the adapted layer computes y = W (B(theta) x) + bias.
Theta is a float32 tensor of shape [S, d/2]; zero angles are exact identity.

The plate is installed with a forward pre-hook, so module names and the
module tree stay exactly as they are. This works the same way on the training
decoder and on the inference handler's decoder.
"""

from __future__ import annotations

import json
from typing import Dict, Iterable, List, Sequence, Tuple

import torch
import torch.nn as nn

DEFAULT_STRIDES: Tuple[int, ...] = (64, 1)
DEFAULT_TARGETS: Tuple[str, ...] = ("q_proj", "k_proj", "v_proj", "o_proj")


def butterfly(x: torch.Tensor, theta: torch.Tensor, strides: Sequence[int]) -> torch.Tensor:
    """Apply the plate to the last axis of x. Computes in float32, returns float32."""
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


def dense_plate(theta: torch.Tensor, strides: Sequence[int]) -> torch.Tensor:
    """Build the plate as an explicit d x d matrix by direct pair indexing.

    Independent of butterfly(): for stage stride t, pair p = g*t + u couples
    index i = g*2t + u (the a slot) with j = i + t (the b slot).
    Returns M such that butterfly(x) == x @ M.T for row vectors x.
    """
    d = theta.shape[-1] * 2
    m = torch.eye(d, dtype=torch.float64)
    for k, t in enumerate(strides):
        r = torch.eye(d, dtype=torch.float64)
        for g in range(d // (2 * t)):
            for u in range(t):
                p = g * t + u
                i = g * 2 * t + u
                j = i + t
                c = float(torch.cos(theta[k][p].double()))
                s = float(torch.sin(theta[k][p].double()))
                r[i, i] = c
                r[i, j] = -s
                r[j, i] = s
                r[j, j] = c
        m = r @ m
    return m


def find_targets(root: nn.Module, targets: Iterable[str] = DEFAULT_TARGETS) -> List[Tuple[str, nn.Linear]]:
    """Linears whose last name component is a LoRA target, in module order.

    This is the same suffix rule PEFT applies to target_modules, so it picks
    the same layers the stock LoRA wraps.
    """
    wanted = set(targets)
    found = []
    for name, mod in root.named_modules():
        if isinstance(mod, nn.Linear) and name.rsplit(".", 1)[-1] in wanted:
            found.append((name, mod))
    return found


class Cartridge(nn.Module):
    """Holds one float32 theta [S, in/2] per target linear and the hooks."""

    def __init__(self, names_and_widths: Sequence[Tuple[str, int]], strides: Sequence[int] = DEFAULT_STRIDES):
        super().__init__()
        self.strides = tuple(int(t) for t in strides)
        self.names = [n for n, _ in names_and_widths]
        self.widths = {n: int(w) for n, w in names_and_widths}
        for n, w in names_and_widths:
            for t in self.strides:
                if w % (2 * t) != 0:
                    raise ValueError(f"width {w} of {n} is not divisible by 2*{t}")
        self.theta = nn.ParameterList(
            [nn.Parameter(torch.zeros(len(self.strides), w // 2, dtype=torch.float32)) for _, w in names_and_widths]
        )
        self._handles: list = []
        self.calls = 0

    def num_params(self) -> int:
        return sum(p.numel() for p in self.theta)

    def install(self, root: nn.Module, targets: Iterable[str] = DEFAULT_TARGETS) -> int:
        found = dict(find_targets(root, targets))
        if sorted(found) != sorted(self.names):
            missing = sorted(set(self.names) - set(found))[:5]
            extra = sorted(set(found) - set(self.names))[:5]
            raise RuntimeError(f"target mismatch: missing {missing}, extra {extra}")
        for i, n in enumerate(self.names):
            mod = found[n]
            if mod.in_features != self.widths[n]:
                raise RuntimeError(f"{n}: in_features {mod.in_features} != {self.widths[n]}")
            self._handles.append(mod.register_forward_pre_hook(self._make_hook(i), with_kwargs=True))
        return len(self._handles)

    def remove(self) -> None:
        for h in self._handles:
            h.remove()
        self._handles = []

    def _make_hook(self, i: int):
        def hook(mod, args, kwargs):
            self.calls += 1
            theta = self.theta[i]
            if args:
                x = args[0]
                y = butterfly(x, theta.to(x.device), self.strides).to(x.dtype)
                return (y,) + tuple(args[1:]), kwargs
            x = kwargs["input"]
            y = butterfly(x, theta.to(x.device), self.strides).to(x.dtype)
            kwargs = dict(kwargs)
            kwargs["input"] = y
            return args, kwargs

        return hook

    def state(self) -> Dict[str, torch.Tensor]:
        return {f"{n}.theta": p.detach().float().cpu().contiguous() for n, p in zip(self.names, self.theta)}

    def save(self, path: str, extra: Dict[str, str] | None = None) -> None:
        from safetensors.torch import save_file

        meta = {"format": "butterfly_plate", "strides": json.dumps(list(self.strides)), "names": json.dumps(self.names)}
        if extra:
            meta.update({k: str(v) for k, v in extra.items()})
        save_file(self.state(), path, metadata=meta)

    @classmethod
    def from_root(cls, root: nn.Module, strides: Sequence[int] = DEFAULT_STRIDES, targets: Iterable[str] = DEFAULT_TARGETS) -> "Cartridge":
        return cls([(n, m.in_features) for n, m in find_targets(root, targets)], strides)

    @classmethod
    def load(cls, path: str) -> "Cartridge":
        from safetensors import safe_open

        with safe_open(path, framework="pt") as f:
            meta = f.metadata()
            names = json.loads(meta["names"])
            strides = json.loads(meta["strides"])
            tensors = {k: f.get_tensor(k) for k in f.keys()}
        if sorted(tensors) != sorted(f"{n}.theta" for n in names):
            raise RuntimeError("saved keys do not match saved names")
        cart = cls([(n, tensors[f"{n}.theta"].shape[1] * 2) for n in names], strides)
        with torch.no_grad():
            for n, p in zip(names, cart.theta):
                p.copy_(tensors[f"{n}.theta"].float())
        return cart
