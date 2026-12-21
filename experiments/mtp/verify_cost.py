#!/usr/bin/env python3
"""Native cost of checking a drafted token: time of a 2-token forward vs a 1-token forward on the shipped runner.

The MTP speed projection assumes that verifying 2 tokens costs about one weight pass (decode is bandwidth bound).
This measures it with the unmodified native library: ecq_score_ids on sequences of length 1, 2, 3 and 4 (each call
starts from an empty state), repeated, in one process; plus the plain decode rate of ecq_generate_ids for reference.
Note: multi-token calls go through the prefill path (GEMM kernels), so this is an upper bound on what a dedicated
2-token verify kernel would cost.

  python3 -B experiments/mtp/verify_cost.py
"""

from __future__ import annotations

import ctypes
import json
import statistics
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.dont_write_bytecode = True
sys.path.insert(0, str(ROOT / "experiments/sct_probe"))
import common as C  # noqa: E402

DYLIB = ROOT / "native/build/libectoquant.dylib"


def main() -> int:
    lib = ctypes.CDLL(str(DYLIB))
    lib.ecq_open.restype = ctypes.c_long
    lib.ecq_open.argtypes = [ctypes.c_char_p, ctypes.c_char_p, ctypes.c_char_p, ctypes.c_long]
    lib.ecq_score_ids.restype = ctypes.c_long
    lib.ecq_score_ids.argtypes = [ctypes.c_long, ctypes.c_char_p, ctypes.c_char_p]
    lib.ecq_generate_ids.restype = ctypes.c_long
    lib.ecq_generate_ids.argtypes = [ctypes.c_long, ctypes.c_char_p, ctypes.c_long, ctypes.c_long, ctypes.c_char_p]
    lib.ecq_last_decode_tok_per_s.restype = ctypes.c_double
    lib.ecq_last_decode_tok_per_s.argtypes = [ctypes.c_long]
    lib.ecq_load_cartridge.argtypes = [ctypes.c_long, ctypes.c_char_p]
    lib.ecq_last_error.restype = ctypes.c_char_p
    h = lib.ecq_open(str(C.MODEL).encode(), None, str(C.TOKDIR).encode(), 2048)
    if h < 0 or lib.ecq_load_cartridge(h, str(C.IDENTITY).encode()) < 0:
        raise RuntimeError(lib.ecq_last_error().decode())
    fast = "--fast" in sys.argv
    if fast:
        lib.ecq_set_fast_prefill.argtypes = [ctypes.c_long, ctypes.c_long]
        lib.ecq_set_fast_prefill(h, 1)
    ids = [int(t) for t in C.PPL_WINDOWS[0].read_text().split()][:8]
    tmp = HERE / "work"
    tmp.mkdir(exist_ok=True)
    out = tmp / "score_tmp.json"
    res = {}
    for rnd in range(2):  # round 0 = warm-up
        for T in (1, 2, 3, 4):
            ts = []
            for _ in range(12):
                t0 = time.perf_counter()
                if lib.ecq_score_ids(h, " ".join(map(str, ids[:T])).encode(), str(out).encode()) < 0:
                    raise RuntimeError(lib.ecq_last_error().decode())
                ts.append(time.perf_counter() - t0)
            if rnd == 1:
                res[f"T{T}_median_s"] = statistics.median(ts)
    rates = []
    for _ in range(3):
        lib.ecq_generate_ids(h, " ".join(map(str, ids)).encode(), 64, 0, str(out).encode())
        rates.append(lib.ecq_last_decode_tok_per_s(h))
    res["decode_tok_per_s_median"] = statistics.median(rates)
    res["decode_step_s"] = 1.0 / res["decode_tok_per_s_median"]
    res["ratio_T2_over_T1"] = res["T2_median_s"] / res["T1_median_s"]
    res["ratio_T2_over_decode_step"] = res["T2_median_s"] / res["decode_step_s"]
    res["fast_prefill"] = fast
    res["note"] = "score calls include state reset and writing top-10 logits JSON per position; prefill-path kernels"
    out.unlink(missing_ok=True)
    (HERE / "results").mkdir(exist_ok=True)
    C.save_json(HERE / ("results/verify_cost_fast.json" if fast else "results/verify_cost.json"), res)
    print(json.dumps(res, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
