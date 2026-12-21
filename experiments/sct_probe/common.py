"""Shared helpers for the SCT probe (experiments only; imports the committed v1 tools without changing them)."""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
WORK = HERE / "work"
MODEL = ROOT / "models/qwen3.8-27b.ecqf"
IDENTITY = ROOT / "models/identity-v1.ecpl"
CARTRIDGE = ROOT / "models/sct_skill_test.ecpl"
TOKDIR = ROOT / "sidecars/qwen3.8-27b"
NATIVE = ROOT / "native/build/ectoquant"
PPL_WINDOWS = (ROOT / "reports/ppl_work/win0.txt", ROOT / "reports/ppl_work/win1.txt")
TARGET_LAYERS = (12, 13, 14, 15)
MLP = ("gate_proj", "up_proj", "down_proj")
GATE_COS, GATE_REL = 0.990, 0.14

sys.dont_write_bytecode = True
sys.path.insert(0, str(ROOT / "python"))
import ecqformat as ef  # noqa: E402


def rel(p: Path | str) -> str:
    """Repo-relative spelling of a path (used for every CLI argument and saved record)."""
    p = Path(p).resolve()
    try:
        return str(p.relative_to(ROOT))
    except ValueError:
        return p.name


def sanitize(text: str) -> str:
    for p, tag in ((str(ROOT) + "/", ""), (str(ROOT), "."), (str(Path.home()), "~")):
        text = text.replace(p, tag)
    return re.sub(r"/(private/)?(var|tmp)/[^\s\"']*", "<tmp>", text)


def save_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(sanitize(json.dumps(obj, indent=1)), encoding="utf-8")


# =============================================================================================
# Skill format checker (one strict definition, used for teacher filtering, OFF and ON)
# =============================================================================================

SCHEMA_KEYS = ("intent", "steps", "verdict")


def strict_check(text: str) -> tuple[bool, str]:
    """True only if the whole reply (after stripping the end-of-turn token and outer whitespace) is one JSON object
    with exactly the keys intent (non-empty str), steps (non-empty list of non-empty str), verdict (non-empty str)."""
    t = text.replace("<|im_end|>", "").strip()
    if not t.startswith("{") or not t.endswith("}"):
        return False, "not a bare JSON object (prose, fences or truncation)"
    try:
        obj = json.loads(t)
    except json.JSONDecodeError as e:
        return False, f"invalid JSON: {e.msg}"
    if not isinstance(obj, dict) or tuple(sorted(obj)) != tuple(sorted(SCHEMA_KEYS)):
        return False, f"keys {sorted(obj) if isinstance(obj, dict) else type(obj).__name__} != {sorted(SCHEMA_KEYS)}"
    if not isinstance(obj["intent"], str) or not obj["intent"].strip():
        return False, "intent is not a non-empty string"
    if not isinstance(obj["verdict"], str) or not obj["verdict"].strip():
        return False, "verdict is not a non-empty string"
    st = obj["steps"]
    if not isinstance(st, list) or not st or not all(isinstance(s, str) and s.strip() for s in st):
        return False, "steps is not a non-empty list of non-empty strings"
    return True, "ok"


# =============================================================================================
# Effective (unrotated) weights of a qlinear: y = Wq . B(theta) . H . S . x  =>  W_eff = Wq B H S
# =============================================================================================


def butterfly_np(x: np.ndarray, theta: np.ndarray, strides: list[int], transpose: bool = False) -> np.ndarray:
    """Apply the plate's Givens butterfly along the last axis (float64 safe). transpose=True applies B^T."""
    d = x.shape[-1]
    lead = x.shape[:-1]
    order = list(range(len(strides)))
    if transpose:
        order = order[::-1]
    for k in order:
        t = strides[k]
        v = x.reshape(*lead, d // (2 * t), 2, t)
        a, b = v[..., 0, :], v[..., 1, :]
        th = theta[k].reshape(d // (2 * t), t)
        if transpose:
            th = -th
        c, s = np.cos(th), np.sin(th)
        x = np.stack([c * a - s * b, s * a + c * b], axis=-2).reshape(*lead, d)
    return x


def fwht_rows(x: np.ndarray, B: int) -> np.ndarray:
    """Orthonormal blockwise Sylvester Hadamard along the last axis (numpy, any float dtype)."""
    sh = x.shape
    y = x.reshape(-1, sh[-1] // B, B).copy()
    h = 1
    while h < B:
        y = y.reshape(y.shape[0], y.shape[1], B // (2 * h), 2, h)
        a, b = y[:, :, :, 0, :].copy(), y[:, :, :, 1, :].copy()
        y[:, :, :, 0, :], y[:, :, :, 1, :] = a + b, a - b
        y = y.reshape(y.shape[0], y.shape[1], B)
        h *= 2
    return (y / np.sqrt(B)).reshape(sh)


def dequant_stored(w, name: str) -> np.ndarray:
    """Stored-domain weight Wq (out x in, float32) dequantized with MLX from the .ecqf words, scales and zeros."""
    import mlx.core as mx

    d = w.manifest["modules"][name]
    q = mx.array(np.asarray(w.raw(d["qweight"])))
    W = mx.dequantize(q, mx.array(w.f32(d["scales"])), mx.array(w.f32(d["zeros"])), group_size=d["group_size"], bits=d["bits"])
    return np.array(W.astype(mx.float32))


def stored_to_eff(Wq: np.ndarray, signs: np.ndarray, B: int, theta: np.ndarray | None = None, strides=None) -> np.ndarray:
    """W_eff = Wq B(theta) H S. Rows r map to r B H S; r B = (B^T r^T)^T, H symmetric."""
    x = Wq if theta is None else butterfly_np(Wq, theta, strides, transpose=True)
    return fwht_rows(x, B) * signs[None, :]


def eff_to_stored(W: np.ndarray, signs: np.ndarray, B: int) -> np.ndarray:
    """Inverse of stored_to_eff with theta = 0: Wq = W S H."""
    return fwht_rows(W * signs[None, :], B)
