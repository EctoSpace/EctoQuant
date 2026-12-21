#!/usr/bin/env python3
"""Minimal Python host for libectoquant: the same C calls as the CLI, through ctypes.

usage: python3 -B experiments/hosts/py_host.py MODEL TOKDIR PROMPT MAX_TOKENS JSON_OUT
"""
import ctypes
import sys
from pathlib import Path

LIB = Path(__file__).resolve().parents[2] / "native/build/libectoquant.dylib"


def main() -> int:
    if len(sys.argv) != 6:
        print(__doc__.strip().splitlines()[-1], file=sys.stderr)
        return 2
    model, tokdir, prompt, n, out = sys.argv[1:]
    lib = ctypes.CDLL(str(LIB))
    lib.ecq_open.restype = ctypes.c_long
    lib.ecq_open.argtypes = [ctypes.c_char_p, ctypes.c_char_p, ctypes.c_char_p, ctypes.c_long]
    lib.ecq_generate.restype = ctypes.c_long
    lib.ecq_generate.argtypes = [ctypes.c_long, ctypes.c_char_p, ctypes.c_long, ctypes.c_long, ctypes.c_long, ctypes.c_char_p]
    lib.ecq_last_decode_tok_per_s.restype = ctypes.c_double
    lib.ecq_last_decode_tok_per_s.argtypes = [ctypes.c_long]
    lib.ecq_close.argtypes = [ctypes.c_long]
    h = lib.ecq_open(model.encode(), None, tokdir.encode(), 4096)
    if h < 0:
        lib.ecq_print_last_error()
        return 1
    if lib.ecq_generate(h, prompt.encode(), int(n), 1, 1, out.encode()) < 0:
        lib.ecq_print_last_error()
        return 1
    print(f"[py_host] decode tok/s: {lib.ecq_last_decode_tok_per_s(h):.2f}")
    lib.ecq_close(h)
    return 0


if __name__ == "__main__":
    sys.exit(main())
