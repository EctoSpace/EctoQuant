#!/usr/bin/env python3
"""Sidecar pinning: the tokenizer and chat-template files must match the SHA-256 hashes the .ecqf pins in
provenance.sidecar_sha256, or every runner refuses to start (fails closed).

  python3 -B python/tests/test_sidecars.py [--model models/qwen3.8-27b-v2.ecqf]
  python3 -B python/tests/test_sidecars.py --model models/qwen3.5-9b/qwen3.5-9b.ecqf

Checks the Python helper (ecqformat.verify_sidecars), the native Metal engine (ectoquant tokenize, macOS), the CUDA
runner (ecq_open in libectoquant.so / ectoquant.dll, when built) and the MLX reference runner (Apple silicon), each
against: the shipped folder (accepted), a copy with one flipped byte (refused), a copy missing tokenizer.json
(refused), and, for the helper, a manifest without pins (refused). Runners not built or not available on this
computer are reported as SKIP. The shipped folder is sidecars/<name> for the model's name (qwen3.8-27b, qwen3.5-9b).
"""

from __future__ import annotations

import argparse
import ctypes
import importlib.util
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "python"))
sys.path.insert(0, str(ROOT))
import ecqformat as ef  # noqa: E402

NATIVE = ROOT / "native/build/ectoquant"
fails = 0


def shipped_sidecars(model: Path) -> Path:
    """sidecars/<name> whose name starts the model file's name (qwen3.8-27b-v2.ecqf -> sidecars/qwen3.8-27b)."""
    for d in sorted((ROOT / "sidecars").iterdir(), key=lambda d: -len(d.name)):
        if d.is_dir() and model.name.startswith(d.name):
            return d
    raise SystemExit(f"no sidecars/<name> folder matches {model.name}")


def skip(name: str, why: str) -> None:
    print(f"SKIP  {name} ({why})")


def cuda_open(model: Path, d: Path) -> tuple[int, str]:
    """ecq_open of the CUDA runner with tokenizer folder d: (handle or negative code, error text). Closed again."""
    from ectoquant.engine_cuda import _bind, dll_path

    lib = _bind(ctypes.CDLL(str(dll_path())))
    h = lib.ecq_open(str(model).encode(), None, str(d).encode(), 512)
    err = (lib.ecq_last_error() or b"").decode("utf-8", "replace")
    if h >= 0:
        lib.ecq_close(h)
    return h, err


def check(name: str, cond: bool) -> None:
    global fails
    fails += 0 if cond else 1
    print(f"{'PASS' if cond else 'FAIL'}  {name}")


def helper_refuses(manifest: dict, d: Path, required: tuple[str, ...]) -> str:
    try:
        ef.verify_sidecars(manifest, d, required)
    except ef.SidecarError as e:
        return str(e)
    return ""


def native_tokenize(model: Path, d: Path, out: Path) -> subprocess.CompletedProcess:
    return subprocess.run([str(NATIVE), "tokenize", "--model", str(model), "--tokenizer-dir", str(d),
                           "--prompt", "Hello, world!", "--raw", "--out", str(out)], capture_output=True, text=True)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", type=Path, default=ROOT / "models/qwen3.8-27b-v2.ecqf")
    a = ap.parse_args()
    if not a.model.is_file():
        print(f"{a.model} not found; pass --model PATH.ecqf (for example models/qwen3.5-9b/qwen3.5-9b.ecqf)")
        return 2
    GOOD = shipped_sidecars(a.model)
    manifest = ef.open_base(a.model).manifest
    req = ("tokenizer.json", "tokenizer_config.json", "chat_template.jinja")
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        flipped, missing = td / "flipped", td / "missing"
        shutil.copytree(GOOD, flipped)
        shutil.copytree(GOOD, missing)
        raw = bytearray((flipped / "tokenizer.json").read_bytes())
        raw[len(raw) // 2] ^= 0x01
        (flipped / "tokenizer.json").write_bytes(bytes(raw))
        (missing / "tokenizer.json").unlink()

        check("helper accepts the shipped sidecars", helper_refuses(manifest, GOOD, req) == "")
        check("helper refuses a one-byte-flipped tokenizer.json", "SHA-256 mismatch" in helper_refuses(manifest, flipped, req))
        check("helper refuses a missing tokenizer.json", "missing required sidecar" in helper_refuses(manifest, missing, req))
        check("helper refuses a model without pins", "no pinned sidecar hashes" in helper_refuses({}, GOOD, req))

        if NATIVE.is_file():
            r = native_tokenize(a.model, GOOD, td / "ids.txt")
            check("native accepts the shipped sidecars", r.returncode == 0 and (td / "ids.txt").read_text().split() == ["9419", "11", "1814", "0"])
            r = native_tokenize(a.model, flipped, td / "ids2.txt")
            check("native refuses a one-byte-flipped tokenizer.json", r.returncode != 0 and "SHA-256 mismatch" in r.stderr)
            r = native_tokenize(a.model, missing, td / "ids3.txt")
            check("native refuses a missing tokenizer.json", r.returncode != 0 and "missing required sidecar" in r.stderr)
        else:
            skip("native Metal engine checks", f"{NATIVE.relative_to(ROOT)} not built; macOS only")

        from ectoquant.engine_cuda import dll_path

        if sys.platform != "darwin" and dll_path().is_file():
            h, err = cuda_open(a.model, GOOD)
            check("CUDA runner accepts the shipped sidecars", h >= 0)
            h, err = cuda_open(a.model, flipped)
            check("CUDA runner refuses a one-byte-flipped tokenizer.json", h < 0 and "SHA-256 mismatch" in err)
            h, err = cuda_open(a.model, missing)
            check("CUDA runner refuses a missing tokenizer.json", h < 0 and "missing required sidecar" in err)
        else:
            skip("CUDA runner checks", "libectoquant.so / ectoquant.dll not built, or macOS")

        if importlib.util.find_spec("mlx") is not None:
            r = subprocess.run([sys.executable, "-B", str(ROOT / "python/reference_runner.py"), "--model", str(a.model), "--tokenizer-dir",
                                str(flipped), "--prompt", "hi", "--max-new-tokens", "1"], capture_output=True, text=True)
            check("reference runner refuses a one-byte-flipped tokenizer.json", r.returncode == 2 and "SHA-256 mismatch" in r.stderr)
        else:
            skip("MLX reference runner check", "MLX not installed; Apple silicon only")
    print(f"\n{'ALL PASS' if not fails else str(fails) + ' FAILED'}")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
