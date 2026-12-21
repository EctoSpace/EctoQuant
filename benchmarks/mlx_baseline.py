#!/usr/bin/env python3
"""mlx-lm baseline helper for fair_baselines.py. Runs a stock mlx-lm model (for example the 4-bit MLX build of the
same checkpoint) on the exact token ids the other runners see. Greedy decoding (mlx-lm default sampler = argmax).

  python3 -B benchmarks/mlx_baseline.py gen   --model DIR_OR_REPO --ids-file IDS --max-tokens 256 --json OUT
  python3 -B benchmarks/mlx_baseline.py score --model DIR_OR_REPO --ids-file IDS --seq-len 512   --json OUT

gen:   first-token latency and decode tok/s; the clock starts after the model is loaded, as for the other runners.
score: next-token NLL over independent windows of --seq-len ids (stride = seq-len), summed in float64.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path


def read_ids(path: str) -> list[int]:
    return [int(x) for x in Path(path).read_text().split()]


def gen(a) -> dict:
    from mlx_lm import load, stream_generate

    model, tok = load(a.model)
    ids = read_ids(a.ids_file)
    out_ids, text, first, last = [], [], None, None
    t0 = time.perf_counter()
    for r in stream_generate(model, tok, ids, max_tokens=a.max_tokens):
        if first is None:
            first = time.perf_counter() - t0
        out_ids.append(int(r.token))
        text.append(r.text)
        last = r
    total = time.perf_counter() - t0
    n = len(out_ids)
    return {"prompt_tokens": len(ids), "new_tokens": n, "first_token_seconds": first,
            "decode_tok_per_s": (n - 1) / (total - first) if n > 1 else None,
            "mlx_generation_tps": getattr(last, "generation_tps", None), "mlx_peak_memory_gb": getattr(last, "peak_memory", None),
            "output_ids": out_ids, "text": "".join(text)}


def score(a) -> dict:
    import mlx.core as mx
    from mlx_lm import load

    model, _ = load(a.model)
    ids = read_ids(a.ids_file)
    nll, count, wins = 0.0, 0, []
    for b in range(0, len(ids) - 1, a.seq_len):
        w = ids[b:b + a.seq_len]
        if len(w) < 2:
            break
        logits = model(mx.array([w]))[0].astype(mx.float32)
        lp = logits - mx.logsumexp(logits, axis=-1, keepdims=True)
        picked = mx.take_along_axis(lp[:-1], mx.array(w[1:])[:, None], axis=-1)[:, 0]
        s = -sum(float(x) for x in picked.tolist())  # float64 sum, like the other runners
        wins.append({"begin": b, "n_pred": len(w) - 1, "nll_sum": s})
        nll += s
        count += len(w) - 1
    return {"nll_sum": nll, "n_pred": count, "ppl": math.exp(nll / max(count, 1)), "windows": wins}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", choices=("gen", "score"))
    ap.add_argument("--model", required=True)
    ap.add_argument("--ids-file", required=True)
    ap.add_argument("--max-tokens", type=int, default=256)
    ap.add_argument("--seq-len", type=int, default=512)
    ap.add_argument("--json", required=True)
    a = ap.parse_args()
    d = gen(a) if a.mode == "gen" else score(a)
    Path(a.json).write_text(json.dumps(d, indent=1), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
