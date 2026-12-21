#!/usr/bin/env python3
"""Calibration capture for Parts 0 and 1: 16 sequences of 128 tokens (8 from our WikiText-2 v2 slice, 8 from short
Python sources of this repo), run through layers 0 to 15 only (loaded on their own, nothing deeper), and the MLP
inputs of layers 12 to 15 saved: mlp_in (input of gate_proj/up_proj) and down_in (input of down_proj).
Sequences 0-5 (wiki) and 8-13 (python) are calibration; 6-7 and 14-15 are held out.

  python3 -B experiments/sct_probe/capture.py
"""

from __future__ import annotations

import json
import resource
import time

import mlx.core as mx
import numpy as np

import common as C
import reference_runner as rr
from partial import PartialModel

SEQ = 128
PY_SOURCES = ("python/ecqformat.py", "python/reference_runner.py", "python/inspect_ecqf.py", "python/wrap_ecqf.py")


def sequences() -> tuple[list[list[int]], list[str]]:
    from tokenizers import Tokenizer

    wiki = [int(t) for t in (C.ROOT / "reports/ppl_work/wikitext2_v2slice_ids.txt").read_text().split()]
    assert len(wiki) == 1024
    seqs = [wiki[i * SEQ:(i + 1) * SEQ] for i in range(8)]
    tags = [f"wikitext2 slice tokens {i * SEQ}-{(i + 1) * SEQ - 1}" for i in range(8)]
    tok = Tokenizer.from_file(str(C.TOKDIR / "tokenizer.json"))
    for src in PY_SOURCES:
        ids = tok.encode((C.ROOT / src).read_text(encoding="utf-8"), add_special_tokens=False).ids
        for start in (len(ids) // 4, len(ids) // 2):
            seqs.append(ids[start:start + SEQ])
            tags.append(f"{src} tokens {start}-{start + SEQ - 1}")
    assert all(len(s) == SEQ for s in seqs) and len(seqs) == 16
    return seqs, tags


def main() -> int:
    C.ef.verify_sidecars(C.ef.open_base(C.MODEL).manifest, C.TOKDIR, ("tokenizer.json",))
    seqs, tags = sequences()
    t0 = time.time()
    w = rr.FileWeights(C.MODEL)
    model = PartialModel(w, range(16))
    print(f"loaded layers 0-15 in {time.time() - t0:.1f} s, peak RSS {rr.peak_rss_gib():.2f} GiB", flush=True)
    store = {i: ([], []) for i in C.TARGET_LAYERS}
    t1 = time.time()
    for s in seqs:
        cap = {i: None for i in C.TARGET_LAYERS}
        model.run_layers(w.embed(s), rr.Cache(model), capture=cap)
        for i in C.TARGET_LAYERS:
            store[i][0].append(np.array(cap[i][0]))
            store[i][1].append(np.array(cap[i][1]))
    for i in C.TARGET_LAYERS:
        np.save(C.WORK / f"mlp_in_L{i}.npy", np.stack(store[i][0]).astype(np.float32))
        np.save(C.WORK / f"down_in_L{i}.npy", np.stack(store[i][1]).astype(np.float32))
    split = {"calibration": [0, 1, 2, 3, 4, 5, 8, 9, 10, 11, 12, 13], "held_out": [6, 7, 14, 15]}
    meta = {"seq_len": SEQ, "sequences": tags, "split": split, "layers": list(C.TARGET_LAYERS),
            "forward_seconds": time.time() - t1, "peak_rss_gib": rr.peak_rss_gib(),
            "ru_maxrss_gib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**30}
    C.save_json(C.WORK / "capture.json", meta)
    print(json.dumps({k: meta[k] for k in ("forward_seconds", "peak_rss_gib")}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
