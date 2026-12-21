"""Butterfly rotation plates (.ecpl cartridges) for the Qwen4-35B-A3B MLX runner.

A plate rotates the input of one linear layer before its unchanged 4-bit weights: y = W (R x). R is a product of
Butterfly stages; stage k with stride t turns every pair (x[i], x[i + t]) inside blocks of 2t values by its own angle,
the same pairing as the Qwen3.8-27B cartridges (python/reference_runner.py butterfly). The model has no base angles,
so with no cartridge every plate is skipped and the model computes exactly as without plates. Several cartridges
stack in order: their stages run one after another, R2(R1(x)).

Plate slots, in every layer (each linear's own input; one plate in front of all 256 routed experts):
  mixer slot   DeltaNet layers: linear_attn.in_proj_qkv, linear_attn.in_proj_z, linear_attn.out_proj
               attention layers: self_attn.q_proj, self_attn.k_proj, self_attn.v_proj, self_attn.o_proj
  mlp slot     mlp.shared_expert.gate_proj, .up_proj, .down_proj, mlp.switch_mlp (routed experts' input)
A cartridge covers any subset (the trainer's default: both slots of layers 30-39), with its own stride list (default
64, 1; every input width is a multiple of 512, so strides up to 256 fit). Inputs are wrapped only when a cartridge
first uses them, so the base model runs untouched until then.

A cartridge binds to the exact model file by a fingerprint: SHA-256 of the sorted (tensor name, tensor SHA-256)
list in the file's manifest. The .ecpl container is the one of python/ecqformat.py.
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "python"))
import ecqformat as ef  # noqa: E402

STRIDES = [64, 1]
FIRST_LAYER = 30
SLOTS = ("all", "mlp", "mixer")
MAX_STAGES = 16


def fingerprint(rd) -> bytes:
    """32 bytes that change with any tensor of the model file."""
    table = sorted((n, t["sha256"]) for n, t in rd.tensors.items())
    return hashlib.sha256(json.dumps(table, separators=(",", ":")).encode()).digest()


def butterfly(x: mx.array, stages) -> mx.array:
    """Apply Butterfly stages [(stride, angles[d / 2]), ...] to the last axis, in float32."""
    d = x.shape[-1]
    lead = x.shape[:-1]
    y = x.astype(mx.float32)
    for t, th in stages:
        v = y.reshape(*lead, d // (2 * t), 2, t)
        a, b = v[..., 0, :], v[..., 1, :]
        th = th.reshape(d // (2 * t), t)
        c, s = mx.cos(th), mx.sin(th)
        y = mx.stack([c * a - s * b, s * a + c * b], axis=-2).reshape(*lead, d)
    return y.astype(x.dtype)


class Plated(nn.Module):
    """Wraps a linear (or the routed experts) and rotates its input by the applied cartridges' stages, then by the
    trainable angles while a trainer has set them. Both are kept outside the module's parameter tree."""

    def __init__(self, inner, in_dim: int) -> None:
        super().__init__()
        self.inner = inner
        object.__setattr__(self, "in_dim", in_dim)
        object.__setattr__(self, "stages", [])  # [(stride, angles[d / 2])] of the applied cartridges, in order
        object.__setattr__(self, "theta_train", None)  # trainer only: angles [len(strides), d / 2] after the stages
        object.__setattr__(self, "train_strides", list(STRIDES))

    def set_stages(self, stages) -> None:
        object.__setattr__(self, "stages", list(stages))

    def set_train(self, theta, strides=None) -> None:
        object.__setattr__(self, "theta_train", theta)
        if strides is not None:
            object.__setattr__(self, "train_strides", list(strides))

    def __call__(self, x, *args):
        st = self.stages
        if self.theta_train is not None:
            st = st + [(t, self.theta_train[k]) for k, t in enumerate(self.train_strides)]
        return self.inner(butterfly(x, st) if st else x, *args)


def targets(model, first_layer: int = 0, last_layer: int | None = None, slot: str = "all"):
    """(plate name, parent module, attribute, input width) for the plate inputs of layers first..last in a slot."""
    a = model.a
    if slot not in SLOTS:
        raise ValueError(f"slot must be one of {', '.join(SLOTS)}")
    last = a.num_hidden_layers - 1 if last_layer is None else last_layer
    out = []
    for i in range(first_layer, last + 1):
        L = model.layers[i]
        if L is None:
            continue
        p = f"layers.{i}."
        if L.linear:
            m = L.linear_attn
            out += [(p + "linear_attn.in_proj_qkv", m, "in_proj_qkv", a.hidden_size),
                    (p + "linear_attn.in_proj_z", m, "in_proj_z", a.hidden_size),
                    (p + "linear_attn.out_proj", m, "out_proj", m.value_dim)]
        else:
            m = L.self_attn
            out += [(p + f"self_attn.{n}", m, n, a.hidden_size) for n in ("q_proj", "k_proj", "v_proj")]
            out.append((p + "self_attn.o_proj", m, "o_proj", m.nh * m.hd))
        se = L.mlp.shared_expert
        out += [(p + "mlp.shared_expert.gate_proj", se, "gate_proj", a.hidden_size),
                (p + "mlp.shared_expert.up_proj", se, "up_proj", a.hidden_size),
                (p + "mlp.shared_expert.down_proj", se, "down_proj", a.shared_expert_intermediate_size),
                (p + "mlp.switch_mlp", L.mlp, "switch_mlp", a.hidden_size)]
    if slot != "all":
        out = [t for t in out if (".mlp." in t[0]) == (slot == "mlp")]
    return out


class Plates:
    """The plated inputs of one loaded model, and the cartridges applied to them."""

    def __init__(self, model, rd) -> None:
        self.fp = fingerprint(rd)
        self.slots = {name: (parent, attr, dim) for name, parent, attr, dim in targets(model)}
        self.mods: dict[str, Plated] = {}  # the inputs wrapped so far
        self.paths: list[Path] = []
        self._parsed: dict[tuple, dict] = {}

    def dim(self, name: str) -> int:
        return self.slots[name][2]

    def wrap(self, name: str) -> Plated:
        """The Plated module for an input, wrapping it on first use."""
        if name not in self.mods:
            parent, attr, dim = self.slots[name]
            cur = getattr(parent, attr)
            w = cur if isinstance(cur, Plated) else Plated(cur, dim)
            setattr(parent, attr, w)
            self.mods[name] = w
        return self.mods[name]

    def read(self, path: Path) -> dict[str, list]:
        """The stages of one cartridge, checked; parsed once per file version (checking the file is the slow part
        of a swap)."""
        st = Path(path).stat()
        key = (str(Path(path).resolve()), st.st_mtime_ns, st.st_size)
        if key not in self._parsed:
            self._parsed[key] = self._read(Path(path))
        return self._parsed[key]

    def _read(self, path: Path) -> dict[str, list]:
        e = ef.read_ecpl(Path(path).read_bytes())
        if e["fingerprint"] != self.fp:
            raise ValueError(f"{Path(path).name} was made for another model (fingerprint mismatch)")
        out = {}
        for p in e["plates"]:
            if p.name not in self.slots:
                raise ValueError(f"{Path(path).name}: plate for unknown input {p.name}")
            d = self.dim(p.name)
            if p.half_dim * 2 != d or not p.strides or any(t < 1 or d % (2 * t) for t in p.strides):
                raise ValueError(f"{Path(path).name}: plate geometry mismatch for {p.name}")
            q = mx.array(memoryview(p.q), dtype=mx.int8).astype(mx.float32) * p.scale
            out[p.name] = [(t, q[k * p.half_dim:(k + 1) * p.half_dim]) for k, t in enumerate(p.strides)]
        return out

    def set(self, paths) -> int:
        """Apply these cartridges in order ([] for none). Returns the number of plated inputs. All files are checked
        before anything changes."""
        paths = [Path(p) for p in paths]
        loaded = [self.read(p) for p in paths]
        stages: dict[str, list] = {}
        for plates in loaded:
            for name, st in plates.items():
                stages.setdefault(name, []).extend(st)
        if any(len(s) > MAX_STAGES for s in stages.values()):
            raise ValueError(f"more than {MAX_STAGES} stages on one input")
        for name in stages:
            self.wrap(name)
        for name, m in self.mods.items():
            m.set_stages(stages.get(name, []))
        mx.eval([th for s in stages.values() for _, th in s])
        self.paths = paths
        return len(stages)

    def clear(self) -> None:
        self.set([])

    def label(self) -> str:
        return " + ".join(p.stem for p in self.paths) or "base"


def build(plates: dict[str, mx.array], fp: bytes, meta: dict, strides=None) -> bytes:
    """An .ecpl from trained angles {name: array[len(strides), d / 2]}, quantized to int8 per plate."""
    strides = list(STRIDES if strides is None else strides)
    import numpy as np

    out = []
    for name, th in sorted(plates.items()):
        a = np.array(th, dtype=np.float32)
        m = float(np.abs(a).max())
        if m == 0.0:
            continue
        scale = np.float32(m / 127.0)
        q = np.clip(np.rint(a / scale), -127, 127).astype(np.int8)
        out.append(ef.Plate(name, strides, a.shape[1], float(scale), q.tobytes()))
    return ef.build_ecpl(out, fp, {**meta, "model": "qwen4-35b-a3b", "strides": strides})
