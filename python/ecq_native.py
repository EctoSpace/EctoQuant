"""Python host for the native runner (native/build/libectoquant.dylib) through ctypes: open a model once, then
generate, score and swap or stack cartridges without reloading it. Standard library only.

    from ecq_native import Native
    with Native("models/qwen3.8-27b-v2.ecqf", "sidecars/qwen3.8-27b") as n:
        n.set_cartridges(["a.ecpl", "b.ecpl"])     # R_b(R_a(x)); [] is the base model
        print(n.generate("Write a haiku.", max_new_tokens=32)["text"])
"""

from __future__ import annotations

import ctypes
import json
import os
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LIB = ROOT / "native" / "build" / "libectoquant.dylib"


class NativeError(RuntimeError):
    pass


def _lib(path: Path = LIB) -> ctypes.CDLL:
    if not path.exists():
        raise NativeError(f"{path} not found; build it with: make -C native")
    lib = ctypes.CDLL(str(path))
    c, L, D = ctypes.c_char_p, ctypes.c_long, ctypes.c_double
    sig = {
        "ecq_open": ([c, c, c, L], L),
        "ecq_load_cartridge": ([L, c], L),
        "ecq_add_cartridge": ([L, c], L),
        "ecq_clear_cartridges": ([L], L),
        "ecq_cartridge_count": ([L], L),
        "ecq_generate": ([L, c, L, L, L, c], L),
        "ecq_generate_ids": ([L, c, L, L, c], L),
        "ecq_score_ids": ([L, c, c], L),
        "ecq_tokenize": ([L, c, L, c], L),
        "ecq_last_decode_tok_per_s": ([L], D),
        "ecq_last_error": ([], c),
        "ecq_close": ([L], L),
    }
    for name, (args, res) in sig.items():
        fn = getattr(lib, name)
        fn.argtypes, fn.restype = args, res
    return lib


def _b(s) -> bytes:
    return str(s).encode("utf-8")


class Native:
    """One loaded model. Cartridges change only the angles of the input rotations; the weights stay as loaded."""

    def __init__(self, model, tokenizer_dir=None, max_ctx: int = 4096, lib: Path = LIB) -> None:
        self.lib = _lib(lib)
        self.model = Path(model)
        self.h = self.lib.ecq_open(_b(self.model), b"", _b(tokenizer_dir or ""), max_ctx)
        if self.h < 0:
            raise NativeError(f"ecq_open: {self._err()}")
        self.cartridges: list[Path] = []
        self._tmp = Path(tempfile.mkdtemp(prefix="ecq_native_"))

    def _err(self) -> str:
        e = self.lib.ecq_last_error()
        return e.decode("utf-8", "replace") if e else "unknown error"

    def _check(self, r, what: str):
        if r < 0:
            raise NativeError(f"{what}: {self._err()}")
        return r

    # ------------------------------------------------------------------ cartridges
    def set_cartridges(self, paths) -> int:
        """Apply these cartridges in order (the second rotates the output of the first); [] returns to the base
        model. Returns the plate count applied (0 when nothing changed). On an error the previous set stays applied."""
        paths = [Path(p) for p in paths]
        if paths == self.cartridges:
            return 0
        old = list(self.cartridges)
        try:
            total = 0
            if not paths:
                self._check(self.lib.ecq_clear_cartridges(self.h), "clear")
            for i, p in enumerate(paths):
                fn = self.lib.ecq_load_cartridge if i == 0 else self.lib.ecq_add_cartridge
                total += self._check(fn(self.h, _b(p)), f"cartridge {p}")
        except NativeError:
            self.cartridges = []
            self.lib.ecq_clear_cartridges(self.h)
            for i, p in enumerate(old):
                (self.lib.ecq_load_cartridge if i == 0 else self.lib.ecq_add_cartridge)(self.h, _b(p))
            self.cartridges = old
            raise
        self.cartridges = paths
        return total

    def cartridge_count(self) -> int:
        return self._check(self.lib.ecq_cartridge_count(self.h), "cartridge count")

    # ------------------------------------------------------------------ running
    def generate(self, prompt: str, max_new_tokens: int = 256, chat: bool = True) -> dict:
        """Greedy generation (chat template, thinking off). Returns the run log: text, ids, timings."""
        out = self._tmp / "gen.json"
        self._check(self.lib.ecq_generate(self.h, _b(prompt), max_new_tokens, 1 if chat else 0, 0, _b(out)), "generate")
        return json.loads(out.read_text(encoding="utf-8"))

    def score_ids(self, ids) -> dict:
        """Top-10 logits at every position of a token-id sequence."""
        out = self._tmp / "score.json"
        self._check(self.lib.ecq_score_ids(self.h, _b(" ".join(map(str, ids))), _b(out)), "score")
        return json.loads(out.read_text(encoding="utf-8"))

    def tokenize(self, text: str, chat: bool = False) -> list[int]:
        out = self._tmp / "ids.txt"
        self._check(self.lib.ecq_tokenize(self.h, _b(text), 1 if chat else 0, _b(out)), "tokenize")
        return [int(x) for x in out.read_text().split()]

    def close(self) -> None:
        if self.h >= 0:
            self.lib.ecq_close(self.h)
            self.h = -1
        for f in self._tmp.glob("*"):
            f.unlink()
        if self._tmp.exists():
            os.rmdir(self._tmp)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
