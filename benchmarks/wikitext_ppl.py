#!/usr/bin/env python3
"""WikiText-2 perplexity on upstream HS-OS's exact "v2 slice", for every runner, on identical token ids.

The slice (transcribed from HSOS3/src/hsos_v2/benchmark_v2.py load_official_wikitext2_test and
upstream HS-OS strided perplexity scoring, as called by hsos_v3/benchmark_v3.py):
  * Salesforce/wikitext, wikitext-2-raw-v1, test split; each row stripped, rows shorter than 40 characters dropped,
    rows joined with a blank line until at least 32000 characters (+2 per row) are collected;
  * tokenized with the model's own Hugging Face tokenizer, no special tokens; the first 1024 ids kept;
  * independent windows of 512 tokens with stride 512 (2 windows, 511 predictions each, 1022 in total);
  * PPL = exp(sum of next-token NLL / number of predictions).

Runners: native exact (ectoquant score), native --fast-prefill, MLX reference, and a llama.cpp GGUF through
benchmarks/build/llama_ppl (same ids; it also proves the GGUF tokenizer yields the same ids). Runs serially.

  python3 -B benchmarks/wikitext_ppl.py --gguf PATH/TO/baseline.gguf [--skip-reference]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))
import ecqformat as ef  # noqa: E402

MODEL = ROOT / "models/qwen3.8-27b-v2.ecqf"
ECPL = ROOT / "models/identity.ecpl"
TOKDIR = ROOT / "sidecars/qwen3.8-27b"
WORK = ROOT / "reports/ppl_work"
MAX_CHARS, MAX_TOKENS, SEQ_LEN, STRIDE = 32000, 1024, 512, 512
# Upstream measurements on the same slice (bf16 activations, CUDA): HSOS3/logs/v3_bench2.log (HS-OS v3) and
# HSOS3/logs/v3_validate_stream.log (dense BF16, streamed layer by layer).
UPSTREAM = {"hsos_v3_ppl": 8.0249, "dense_bf16_ppl": 7.5686}


def sanitize(text: str) -> str:
    for p, tag in ((str(ROOT), "."), (str(Path.home()), "~")):
        text = text.replace(p, tag)
    return text


def load_slice() -> tuple[str, str]:
    from datasets import load_dataset

    ds = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")
    parts, total = [], 0
    for row in ds:
        txt = row.get("text", "").strip()
        if len(txt) < 40:
            continue
        parts.append(txt)
        total += len(txt) + 2
        if total >= MAX_CHARS:
            break
    return "\n\n".join(parts), f"Salesforce/wikitext wikitext-2-raw-v1 test (datasets fingerprint {ds._fingerprint})"


def windows(n: int) -> list[tuple[int, int]]:
    out = []
    for begin in range(0, n - 1, STRIDE):
        end = min(begin + SEQ_LEN, n)
        if end - begin >= 2:
            out.append((begin, end))
        if end == n:
            break
    return out


def ppl_from(nll_sum: float, count: int) -> float:
    return math.exp(min(nll_sum / max(count, 1), 20.0))


def run_native(ids: list[int], fast: bool) -> dict:
    nll, count, secs = 0.0, 0, 0.0
    for wi, (b, e) in enumerate(windows(len(ids))):
        f = WORK / f"win{wi}.txt"
        f.write_text(" ".join(map(str, ids[b:e])))
        j = WORK / f"native{'_fast' if fast else ''}_win{wi}.json"
        t0 = time.perf_counter()
        r = subprocess.run([str(ROOT / "native/build/ectoquant"), "score", "--model", str(MODEL), "--tokenizer-dir", str(TOKDIR),
                            "--ecpl", str(ECPL), "--ids-file", str(f), "--json", str(j)] + (["--fast-prefill"] if fast else []),
                           capture_output=True, text=True)
        secs += time.perf_counter() - t0
        if r.returncode != 0:
            raise RuntimeError(r.stderr[-2000:])
        lp = json.loads(j.read_text())["logprob_next"]
        assert len(lp) == e - b - 1
        nll -= sum(lp)
        count += len(lp)
    return {"nll_sum": nll, "n_pred": count, "ppl": ppl_from(nll, count), "seconds": secs}


def run_reference(ids: list[int]) -> dict:
    nll, count = 0.0, 0
    for wi, (b, e) in enumerate(windows(len(ids))):
        f = WORK / f"win{wi}.txt"
        f.write_text(" ".join(map(str, ids[b:e])))
        j = WORK / f"ref_win{wi}.json"
        r = subprocess.run([sys.executable, "-B", str(ROOT / "python/reference_runner.py"), "--model", str(MODEL), "--ecpl", str(ECPL),
                            "--ids-file", str(f), "--score-json", str(j)], capture_output=True, text=True)
        if r.returncode != 0:
            raise RuntimeError(r.stderr[-2000:])
        lp = json.loads(j.read_text())["logprob_next"]
        assert len(lp) == e - b - 1
        nll -= sum(lp)
        count += len(lp)
    return {"nll_sum": nll, "n_pred": count, "ppl": ppl_from(nll, count)}


def run_llama(gguf: Path, ids_file: Path, text_file: Path) -> dict:
    exe = ROOT / "benchmarks/build/llama_ppl"
    if not exe.exists():
        raise RuntimeError("build the harness first: make -C benchmarks")
    t0 = time.perf_counter()
    r = subprocess.run([str(exe), str(gguf), str(ids_file), str(SEQ_LEN), str(text_file)], capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(r.stderr[-2000:])
    d = json.loads(r.stdout)
    d["seconds"] = time.perf_counter() - t0
    d["gguf"] = gguf.name
    return d


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--gguf", type=Path, default=os.environ.get("ECQ_BASELINE_GGUF"), help="baseline GGUF (or $ECQ_BASELINE_GGUF)")
    ap.add_argument("--skip-reference", action="store_true", help="skip the MLX reference runner")
    ap.add_argument("--out", type=Path, default=ROOT / "reports/ppl_wikitext2.json")
    a = ap.parse_args()
    if not a.gguf or not Path(a.gguf).exists():
        ap.error("--gguf (or $ECQ_BASELINE_GGUF) must name an existing baseline GGUF")
    WORK.mkdir(parents=True, exist_ok=True)

    ef.verify_sidecars(ef.open_base(MODEL).manifest, TOKDIR, ("tokenizer.json", "tokenizer_config.json"))
    from transformers import AutoTokenizer

    text, source = load_slice()
    tok = AutoTokenizer.from_pretrained(str(TOKDIR), local_files_only=True)
    ids = tok(text, add_special_tokens=False)["input_ids"][:MAX_TOKENS]
    ids_file, text_file = WORK / "wikitext2_v2slice_ids.txt", WORK / "wikitext2_v2slice.txt"
    ids_file.write_text(" ".join(map(str, ids)))
    text_file.write_text(text, encoding="utf-8")
    res = {"slice": {"source": source, "max_chars": MAX_CHARS, "chars": len(text), "max_tokens": MAX_TOKENS, "tokens": len(ids),
                     "seq_len": SEQ_LEN, "stride": STRIDE, "windows": windows(len(ids)),
                     "text_sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(),
                     "ids_sha256": hashlib.sha256(" ".join(map(str, ids)).encode()).hexdigest()},
           "upstream": UPSTREAM, "runners": {}}
    print(f"slice: {len(text)} chars, {len(ids)} ids, windows {res['slice']['windows']}", flush=True)
    for name, fn in (("ectoquant_native", lambda: run_native(ids, False)), ("ectoquant_native_fast_prefill", lambda: run_native(ids, True)),
                     ("llama_cpp_gguf", lambda: run_llama(Path(a.gguf), ids_file, text_file))):
        res["runners"][name] = fn()
        print(f"  {name:30s} PPL {res['runners'][name]['ppl']:.4f}  ({res['runners'][name]['n_pred']} predictions)", flush=True)
    if not a.skip_reference:
        res["runners"]["ectoquant_reference_mlx"] = run_reference(ids)
        print(f"  {'ectoquant_reference_mlx':30s} PPL {res['runners']['ectoquant_reference_mlx']['ppl']:.4f}", flush=True)
    a.out.write_text(sanitize(json.dumps(res, indent=1)), encoding="utf-8")
    print(f"wrote {a.out.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
