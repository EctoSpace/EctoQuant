#!/usr/bin/env python3
"""Head-to-head benchmark on this Mac: EctoQuant native Metal runner vs a llama.cpp 4-bit GGUF baseline
(and, optionally, the MLX reference runner). Everything runs serially (never two models at once), greedy,
same coding prompt, same chat-templated prompt text (thinking disabled).

Runners: native (exact default prefill), native_fast (same binary with the opt-in --fast-prefill half-precision
GEMM), llama.cpp. Each gets one unmeasured warm-up, then --repeats measured runs; the order rotates between
repeats so no runner always goes first. Reports min / median / max. Logs are written with local absolute paths
replaced by "." (repo) and "~" (home).

Measures: first-token latency, decode tok/s, memory, and the generated code.
  * native: weights are mapped for the GPU only (no CPU page-table entries), so RSS omits them; memory is
    resident weight pages (mincore over the mapping) + private physical footprint, reported by the engine.
  * llama.cpp / MLX: maximum resident set size from /usr/bin/time -l (their weights are CPU-touched).
Also records llama-bench pp/tg for the baseline.

  python3 -B benchmarks/run_benchmark.py --gguf PATH/TO/model.gguf [--max-tokens 256] [--repeats 3] [--with-reference]
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import re
import statistics
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TOKDIR = Path("sidecars/qwen3.8-27b")
MODEL = Path("models/qwen3.8-27b-v2.ecqf")
ECPL = Path("models/identity.ecpl")
PROMPT = ("Write a Python function `merge_intervals(intervals)` that merges overlapping closed intervals and returns "
          "them sorted. Include a docstring and a short usage example.")


def sanitize(text: str) -> str:
    """Strip local absolute paths from logs before they are written under reports/."""
    for p, tag in ((str(ROOT), "."), (str(Path.home()), "~")):
        text = text.replace(p, tag)
    return text


def time_l(cmd: list[str], log: Path) -> tuple[int, dict, str, str]:
    r = subprocess.run(["/usr/bin/time", "-l", *cmd], capture_output=True, text=True, cwd=ROOT)
    log.write_text(sanitize(f"$ {' '.join(cmd)}\n--- stdout\n{r.stdout}\n--- stderr\n{r.stderr}"), encoding="utf-8")
    mem = {}
    m = re.search(r"(\d+)\s+maximum resident set size", r.stderr)
    if m:
        mem["max_rss_gib"] = int(m.group(1)) / 2**30
    m = re.search(r"(\d+)\s+peak memory footprint", r.stderr)
    if m:
        mem["peak_footprint_gib"] = int(m.group(1)) / 2**30
    return r.returncode, mem, r.stdout, r.stderr


def chat_text() -> str:
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(str(ROOT / TOKDIR), local_files_only=True)
    return tok.apply_chat_template([{"role": "user", "content": PROMPT}], tokenize=False, add_generation_prompt=True,
                                   enable_thinking=False)


def run_native(n: int, out: Path, tag: str, fast: bool = False) -> dict:
    name = "native_fast" if fast else "native"
    j = out / f"{name}_{tag}.json"
    rc, mem, so, se = time_l(["native/build/ectoquant", "run", "--model", str(MODEL), "--tokenizer-dir", str(TOKDIR), "--ecpl", str(ECPL),
                              "--prompt", PROMPT, "--max-tokens", str(n), "--json", os.path.relpath(j, ROOT)]
                             + (["--fast-prefill"] if fast else []), out / f"{name}_{tag}.log")
    if rc != 0:
        raise RuntimeError(se[-2000:])
    d = json.loads(j.read_text())
    if d.get("fast_prefill") is not fast:
        raise RuntimeError(f"{name}: run log says fast_prefill={d.get('fast_prefill')}")
    j.write_text(sanitize(j.read_text()), encoding="utf-8")
    return {"fast_prefill": fast, "prompt_tokens": d["prompt_tokens"], "new_tokens": d["new_tokens"], "first_token_seconds": d["first_token_seconds"],
            "decode_tok_per_s": d["decode_tok_per_s"], "memory_gib": d["total_resident_gib"],
            "weights_resident_gib": d["weights_resident_gib"], "private_footprint_gib": d["phys_footprint_gib"], **mem,
            "output_ids": d["output_ids"], "text": d["text"]}


def run_llama(gguf: Path, n: int, prompt_file: Path, out: Path, tag: str) -> dict:
    rc, mem, so, se = time_l(["llama-completion", "-m", str(gguf), "-f", os.path.relpath(prompt_file, ROOT), "-n", str(n), "--temp", "0",
                              "-ngl", "999", "-c", "4096", "--no-warmup", "-no-cnv", "--no-display-prompt"], out / f"llama_{tag}.log")
    if rc != 0:
        raise RuntimeError(se[-2000:])
    pe = re.search(r"prompt eval time =\s*([\d.]+) ms /\s*(\d+) tokens", se)
    ev = re.search(r"\s eval time =\s*([\d.]+) ms /\s*(\d+) runs", se)
    if not (pe and ev):
        raise RuntimeError("could not parse llama.cpp timings")
    return {"prompt_tokens": int(pe.group(2)), "new_tokens": int(ev.group(2)) + 1, "first_token_seconds": float(pe.group(1)) / 1e3,
            "decode_tok_per_s": int(ev.group(2)) / (float(ev.group(1)) / 1e3), "memory_gib": mem.get("max_rss_gib"), **mem,
            "text": so}


def run_reference(n: int, out: Path, tag: str) -> dict:
    j = out / f"reference_{tag}.json"
    rc, mem, so, se = time_l([sys.executable, "-B", "python/reference_runner.py", "--model", str(MODEL), "--tokenizer-dir", str(TOKDIR),
                              "--prompt", PROMPT, "--max-new-tokens", str(n), "--json", os.path.relpath(j, ROOT), "--ecpl", str(ECPL)],
                             out / f"reference_{tag}.log")
    if rc != 0:
        raise RuntimeError(se[-2000:])
    d = json.loads(j.read_text())
    j.write_text(sanitize(j.read_text()), encoding="utf-8")
    return {"prompt_tokens": d["prompt_tokens"], "new_tokens": d["new_tokens"], "first_token_seconds": d["first_token_seconds"],
            "decode_tok_per_s": d["decode_tok_per_s"], "memory_gib": mem.get("max_rss_gib"), **mem, "output_ids": d["output_ids"],
            "text": d["text"]}


def run_llama_bench(gguf: Path, out: Path) -> dict:
    r = subprocess.run(["llama-bench", "-m", str(gguf), "-p", "42", "-n", "128", "-r", "3", "-o", "json"], capture_output=True, text=True)
    (out / "llama_bench.json").write_text(sanitize(r.stdout))
    rows = json.loads(r.stdout)
    return {f"{'pp' if x['n_prompt'] else 'tg'}{x['n_prompt'] or x['n_gen']}_tok_per_s": x["avg_ts"] for x in rows}


def summarize(runs: list[dict]) -> dict:
    s = {}
    for k in ("first_token_seconds", "decode_tok_per_s", "memory_gib"):
        v = [r[k] for r in runs if r.get(k) is not None]
        s[k] = {"min": min(v), "median": statistics.median(v), "max": max(v)}
    return s


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--gguf", type=Path, default=os.environ.get("ECQ_BASELINE_GGUF"), help="baseline GGUF (or $ECQ_BASELINE_GGUF)")
    ap.add_argument("--max-tokens", type=int, default=256)
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--with-reference", action="store_true")
    ap.add_argument("--out", type=Path, default=ROOT / "reports/m3_bench")
    a = ap.parse_args()
    if not a.gguf or not Path(a.gguf).exists():
        ap.error("--gguf (or $ECQ_BASELINE_GGUF) must name an existing baseline GGUF")
    a.out.mkdir(parents=True, exist_ok=True)
    pf = a.out / "llama_prompt.txt"
    pf.write_text(chat_text(), encoding="utf-8")
    hw = subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string", "hw.memsize"], capture_output=True, text=True).stdout.split("\n")
    res = {"date": time.strftime("%Y-%m-%d %H:%M"), "machine": hw[0], "ram_gib": int(hw[1]) / 2**30, "macos": platform.mac_ver()[0],
           "prompt": PROMPT, "max_tokens": a.max_tokens, "decoding": "greedy", "repeats": a.repeats,
           "baseline_gguf": Path(a.gguf).name, "baseline_gguf_gib": Path(a.gguf).stat().st_size / 2**30,
           "ecqf_gib": (ROOT / MODEL).stat().st_size / 2**30, "native": [], "native_fast": [], "llama": [], "reference": []}
    runners = ("native", "native_fast", "llama")
    run_native(8, a.out, "warmup")
    run_native(8, a.out, "warmup", fast=True)
    run_llama(Path(a.gguf), 8, pf, a.out, "warmup")
    for i in range(a.repeats):
        order = runners[i % 3:] + runners[:i % 3]  # rotate so no runner always goes first
        for who in order:
            if who == "llama":
                res["llama"].append(run_llama(Path(a.gguf), a.max_tokens, pf, a.out, f"run{i}"))
            else:
                res[who].append(run_native(a.max_tokens, a.out, f"run{i}", fast=who == "native_fast"))
            r = res[who][-1]
            print(f"  repeat {i} {who:11s} ttft {r['first_token_seconds']:.3f} s  decode {r['decode_tok_per_s']:.2f} tok/s  "
                  f"memory {r['memory_gib']:.2f} GiB", flush=True)
    if a.with_reference:
        run_reference(8, a.out, "warmup")
        res["reference"].append(run_reference(a.max_tokens, a.out, "run0"))
    res["summary"] = {k: summarize(res[k]) for k in ("native", "native_fast", "llama", "reference") if res[k]}
    nat = [r["output_ids"] for r in res["native"]]
    fst = [r["output_ids"] for r in res["native_fast"]]
    res["native_outputs_identical_across_repeats"] = all(x == nat[0] for x in nat)
    res["native_fast_outputs_identical_across_repeats"] = all(x == fst[0] for x in fst)
    res["native_fast_equals_native_output"] = fst[0] == nat[0]
    if res["reference"]:
        res["native_equals_reference_output"] = res["reference"][0]["output_ids"] == nat[0]
    res["llama_bench"] = run_llama_bench(Path(a.gguf), a.out)
    (a.out / "results.json").write_text(sanitize(json.dumps(res, indent=1)), encoding="utf-8")
    print(f"\n{'runner':12s} {'TTFT s (min/med/max)':>24s} {'decode tok/s (min/med/max)':>30s} {'memory GiB':>12s}")
    for k, s in res["summary"].items():
        print(f"{k:12s} {s['first_token_seconds']['min']:7.3f} {s['first_token_seconds']['median']:7.3f} {s['first_token_seconds']['max']:7.3f}"
              f"   {s['decode_tok_per_s']['min']:8.2f} {s['decode_tok_per_s']['median']:8.2f} {s['decode_tok_per_s']['max']:8.2f}"
              f"   {s['memory_gib']['median']:9.2f}")
    print("native output identical across repeats:", res["native_outputs_identical_across_repeats"],
          "| native_fast identical across repeats:", res["native_fast_outputs_identical_across_repeats"],
          "| native_fast == native:", res["native_fast_equals_native_output"],
          "| native == reference:", res.get("native_equals_reference_output"))
    print("llama-bench:", {k: round(v, 2) for k, v in res["llama_bench"].items()})
    return 0


if __name__ == "__main__":
    sys.exit(main())
