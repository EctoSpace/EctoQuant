#!/usr/bin/env python3
"""WikiText-2 perplexity on the FULL test split, for every runner, on identical token ids, resumable per runner.

Protocol (an extension of upstream HS-OS's "v2 slice", see wikitext_ppl.py, not the usual literature protocol):
  * Salesforce/wikitext, wikitext-2-raw-v1, test split; each row stripped, rows shorter than 40 characters dropped
    (upstream's filter), rows joined with a blank line; here ALL rows are kept instead of stopping at 32000 chars;
  * tokenized with the model's own Hugging Face tokenizer, no special tokens;
  * independent windows of 512 ids, stride 512, no overlap, every next token in a window scored; the last partial
    window is kept, exactly as upstream's window loop does;
  * PPL = exp(sum of next-token NLL / number of predictions), NLL summed in float64.
The first 1024 ids are the v2 slice itself (checked against reports/ppl_wikitext2.json), so --scope slice reproduces
the M3 numbers. Literature numbers (stride 512 inside a 2048 or 4096 context, raw unfiltered text) are not
comparable; only the rows of this table are comparable with each other.

Runners:
  native        EctoQuant native Metal, exact prefill, through libectoquant.dylib in ONE process (ecq_score_ids
                resets all state per call, so every window is independent, the same math as `ectoquant score`).
                Progress is saved per window, so an interrupted run resumes.
  native --fast the same with the opt-in --fast-prefill path.
  --gguf PATH   llama.cpp through benchmarks/build/llama_ppl (also proves the GGUF tokenizer yields the same ids).
  --mlx DIR     a stock mlx-lm model through benchmarks/mlx_baseline.py score.

  python3 -B benchmarks/wikitext_full_ppl.py prepare
  python3 -B benchmarks/wikitext_full_ppl.py run --runner native [--fast] [--scope full|slice]
  python3 -B benchmarks/wikitext_full_ppl.py run --gguf PATH [--scope full|slice]
  python3 -B benchmarks/wikitext_full_ppl.py run --mlx DIR [--scope full|slice]
  python3 -B benchmarks/wikitext_full_ppl.py report

Results: reports/fair_baselines/ppl/<runner>__<scope>.json and reports/fair_baselines/ppl/summary.json.
"""

from __future__ import annotations

import argparse
import ctypes
import hashlib
import json
import math
import os
import random
import re
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MODEL = ROOT / "models/qwen3.8-27b-v2.ecqf"
ECPL = ROOT / "models/identity.ecpl"
TOKDIR = ROOT / "sidecars/qwen3.8-27b"
DYLIB = ROOT / "native/build/libectoquant.dylib"
WORK = ROOT / "reports/fair_baselines/ppl_work"
OUT = ROOT / "reports/fair_baselines/ppl"
SEQ_LEN, MIN_CHARS, SLICE_IDS = 512, 40, 1024
ECQ, ECQ_FAST = "ectoquant_native", "ectoquant_native_fast_prefill"
sys.path.insert(0, str(ROOT / "python"))


def sanitize(text: str) -> str:
    for p, tag in ((str(ROOT), "."), (str(Path.home()), "~")):
        text = text.replace(p, tag)
    return text


def save(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(sanitize(json.dumps(obj, indent=1)), encoding="utf-8")
    tmp.replace(path)


def slug(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9]+", "_", name).strip("_")[:64]


def sha(ids: list[int]) -> str:
    return hashlib.sha256(" ".join(map(str, ids)).encode()).hexdigest()


def windows(n: int) -> list[tuple[int, int]]:
    out = []
    for begin in range(0, n - 1, SEQ_LEN):
        end = min(begin + SEQ_LEN, n)
        if end - begin >= 2:
            out.append((begin, end))
        if end == n:
            break
    return out


def prepare() -> dict:
    """Build (or load) the full-split ids. Asserts the first 1024 ids equal the M3 v2 slice."""
    meta_f, ids_f, text_f = WORK / "full_meta.json", WORK / "full_ids.txt", WORK / "full_text.txt"
    if meta_f.exists() and ids_f.exists():
        return json.loads(meta_f.read_text())
    import ecqformat as ef
    from datasets import load_dataset
    from transformers import AutoTokenizer

    ef.verify_sidecars(ef.open_base(MODEL).manifest, TOKDIR, ("tokenizer.json", "tokenizer_config.json"))
    ds = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")
    parts = [t for t in (row.get("text", "").strip() for row in ds) if len(t) >= MIN_CHARS]
    text = "\n\n".join(parts)
    tok = AutoTokenizer.from_pretrained(str(TOKDIR), local_files_only=True)
    ids = tok(text, add_special_tokens=False)["input_ids"]
    m3 = json.loads((ROOT / "reports/ppl_wikitext2.json").read_text())["slice"]
    if sha(ids[:SLICE_IDS]) != m3["ids_sha256"]:
        raise SystemExit("first 1024 full-split ids differ from the M3 v2 slice; refusing to continue")
    WORK.mkdir(parents=True, exist_ok=True)
    ids_f.write_text(" ".join(map(str, ids)))
    text_f.write_text(text, encoding="utf-8")
    (WORK / "slice_ids.txt").write_text(" ".join(map(str, ids[:SLICE_IDS])))
    (WORK / "slice_text.txt").write_text(Path(ROOT / "reports/ppl_work/wikitext2_v2slice.txt").read_text(encoding="utf-8")
                                         if (ROOT / "reports/ppl_work/wikitext2_v2slice.txt").exists() else "", encoding="utf-8")
    meta = {"source": f"Salesforce/wikitext wikitext-2-raw-v1 test (datasets fingerprint {ds._fingerprint})", "rows_total": len(ds),
            "rows_kept": len(parts), "chars": len(text), "text_sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(),
            "ids": len(ids), "ids_sha256": sha(ids), "first_1024_ids_sha256": sha(ids[:SLICE_IDS]), "first_1024_equal_m3_slice": True,
            "seq_len": SEQ_LEN, "stride": SEQ_LEN, "windows": len(windows(len(ids))),
            "predictions": sum(e - b - 1 for b, e in windows(len(ids)))}
    save(meta_f, meta)
    return meta


def load_ids(scope: str) -> tuple[list[int], Path, Path]:
    prepare()
    if scope == "slice":
        return [int(x) for x in (WORK / "slice_ids.txt").read_text().split()], WORK / "slice_ids.txt", WORK / "slice_text.txt"
    return [int(x) for x in (WORK / "full_ids.txt").read_text().split()], WORK / "full_ids.txt", WORK / "full_text.txt"


def finish(name: str, scope: str, ids: list[int], wins: list[dict], seconds: float, extra: dict | None = None) -> dict:
    expect = [(b, e - b - 1) for b, e in windows(len(ids))]
    got = [(w["begin"], w["n_pred"]) for w in wins]
    if got != expect:
        raise RuntimeError(f"{name}: windows differ from the protocol ({len(got)} vs {len(expect)})")
    nll = math.fsum(w["nll_sum"] for w in wins)
    n = sum(w["n_pred"] for w in wins)
    rec = {"runner": name, "scope": scope, "ids": len(ids), "ids_sha256": sha(ids), "n_pred": n, "nll_sum": nll,
           "ppl": math.exp(nll / n), "seconds": seconds, "windows": wins, **(extra or {})}
    save(OUT / f"{slug(name)}__{scope}.json", rec)
    print(f"{name} [{scope}] PPL {rec['ppl']:.4f} over {n} predictions in {seconds:.0f} s", flush=True)
    return rec


def run_native(scope: str, fast: bool, model: Path | None = None, tokdir: Path | None = None) -> dict:
    ids, _, _ = load_ids(scope)
    name = (ECQ_FAST if fast else ECQ) + (f" [{model.stem}]" if model else "")
    prog = WORK / f"{slug(name)}__{scope}.progress.jsonl"
    done = {}
    if prog.exists():
        for ln in prog.read_text().splitlines():
            if ln.strip():
                w = json.loads(ln)
                done[w["begin"]] = w
    lib = ctypes.CDLL(str(DYLIB))
    lib.ecq_open.restype = ctypes.c_long
    lib.ecq_open.argtypes = [ctypes.c_char_p, ctypes.c_char_p, ctypes.c_char_p, ctypes.c_long]
    for fn in ("ecq_load_cartridge", "ecq_score_ids"):
        getattr(lib, fn).restype = ctypes.c_long
    lib.ecq_load_cartridge.argtypes = [ctypes.c_long, ctypes.c_char_p]
    lib.ecq_set_fast_prefill.argtypes = [ctypes.c_long, ctypes.c_long]
    lib.ecq_score_ids.argtypes = [ctypes.c_long, ctypes.c_char_p, ctypes.c_char_p]
    lib.ecq_last_error.restype = ctypes.c_char_p
    h = lib.ecq_open(str(model or MODEL).encode(), None, str(tokdir or TOKDIR).encode(), 2048 if model else 0)
    if h < 0:
        raise RuntimeError(lib.ecq_last_error().decode())
    if fast:
        lib.ecq_set_fast_prefill(h, 1)
    if model is None and lib.ecq_load_cartridge(h, str(ECPL).encode()) < 0:  # another .ecqf runs with its stored plates
        raise RuntimeError(lib.ecq_last_error().decode())
    tmp = WORK / f"{slug(name)}_window.json"
    wl = windows(len(ids))
    t0, secs = time.perf_counter(), sum(w.get("seconds", 0.0) for w in done.values())
    with open(prog, "a", encoding="utf-8") as pf:
        for wi, (b, e) in enumerate(wl):
            if b in done:
                continue
            t = time.perf_counter()
            if lib.ecq_score_ids(h, " ".join(map(str, ids[b:e])).encode(), str(tmp).encode()) < 0:
                raise RuntimeError(lib.ecq_last_error().decode())
            d = json.loads(tmp.read_text())
            if d.get("fast_prefill") is not fast or len(d["logprob_next"]) != e - b - 1:
                raise RuntimeError(f"window {wi}: unexpected score output")
            w = {"begin": b, "n_pred": e - b - 1, "nll_sum": -math.fsum(d["logprob_next"]), "seconds": time.perf_counter() - t}
            done[b] = w
            pf.write(json.dumps(w) + "\n")
            pf.flush()
            if wi % 25 == 0 or wi == len(wl) - 1:
                n = sum(x["n_pred"] for x in done.values())
                print(f"  window {wi + 1}/{len(wl)}  running PPL {math.exp(math.fsum(x['nll_sum'] for x in done.values()) / n):.4f}  "
                      f"{w['seconds']:.2f} s/window  elapsed {time.perf_counter() - t0:.0f} s", flush=True)
    secs += time.perf_counter() - t0
    tmp.unlink(missing_ok=True)
    return finish(name, scope, ids, [done[b] for b, _ in wl], secs, {"fast_prefill": fast, "process": "one process, libectoquant ecq_score_ids per window"})


def run_gguf(path: Path, scope: str) -> dict:
    ids, ids_f, text_f = load_ids(scope)
    exe = ROOT / "benchmarks/build/llama_ppl"
    if not exe.exists():
        raise SystemExit("build the harness first: make -C benchmarks")
    t0 = time.perf_counter()
    args = [str(exe), str(path), str(ids_f), str(SEQ_LEN)] + ([str(text_f)] if text_f.stat().st_size else [])
    r = subprocess.run(args, capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(r.stderr[-2000:])
    d = json.loads(r.stdout)
    if "gguf_tokenizer_matches_ids" in d and not d["gguf_tokenizer_matches_ids"]:
        raise RuntimeError(f"{path.name}: GGUF tokenizer ids differ from the HF ids (prefix {d['gguf_tokenizer_matching_prefix']})")
    return finish(f"gguf:{path.name}", scope, ids, d["windows"], time.perf_counter() - t0,
                  {"gguf": path.name, "gguf_tokenizer_matches_ids": d.get("gguf_tokenizer_matches_ids")})


def run_mlx(model_dir: Path, scope: str) -> dict:
    ids, ids_f, _ = load_ids(scope)
    j = WORK / f"mlx_{slug(model_dir.name)}_{scope}.json"
    t0 = time.perf_counter()
    r = subprocess.run([sys.executable, "-B", str(ROOT / "benchmarks/mlx_baseline.py"), "score", "--model", str(model_dir),
                        "--ids-file", str(ids_f), "--seq-len", str(SEQ_LEN), "--json", str(j)], capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(r.stderr[-2000:])
    d = json.loads(j.read_text())
    return finish(f"mlx:{model_dir.name}", scope, ids, d["windows"], time.perf_counter() - t0, {"mlx_model": model_dir.name})


def paired_ratio_ci(base: list[dict], other: list[dict], reps: int = 4000, seed: int = 1234) -> tuple[float, float, float]:
    """PPL(other) / PPL(base) with a 95% paired bootstrap interval, resampling whole windows."""
    rng = random.Random(seed)
    d = [(o["nll_sum"] - b["nll_sum"], b["n_pred"]) for b, o in zip(base, other)]
    point = math.exp(math.fsum(x for x, _ in d) / sum(n for _, n in d))
    stats = []
    for _ in range(reps):
        pick = [d[rng.randrange(len(d))] for _ in d]
        stats.append(math.exp(math.fsum(x for x, _ in pick) / sum(n for _, n in pick)))
    stats.sort()
    return point, stats[int(0.025 * reps)], stats[int(0.975 * reps) - 1]


def report(base_runner: str = ECQ) -> dict:
    meta = prepare()
    res = {"protocol": meta, "scopes": {}}
    for scope in ("slice", "full"):
        recs = {}
        for f in sorted(OUT.glob(f"*__{scope}.json")):
            r = json.loads(f.read_text())
            recs[r["runner"]] = r
        if not recs:
            continue
        rows = {}
        base = recs.get(base_runner) or next((recs[k] for k in recs if k.startswith(ECQ)), None)
        base_name = base["runner"] if base else base_runner
        for name, r in recs.items():
            row = {"ppl": r["ppl"], "n_pred": r["n_pred"], "seconds": r["seconds"], "ids_sha256": r["ids_sha256"]}
            if base and name != base_name and len(r["windows"]) >= 30:  # a 2-window slice has no meaningful interval
                if r["ids_sha256"] != base["ids_sha256"]:
                    raise SystemExit(f"{name} scored different ids than {base_name}")
                p, lo, hi = paired_ratio_ci(base["windows"], r["windows"])
                row.update({"ratio_vs_native": p, "ratio_ci95": [lo, hi], "differs_from_native": not (lo <= 1.0 <= hi)})
            rows[name] = row
        res["scopes"][scope] = rows
    save(OUT / "summary.json", res)
    for scope, rows in res["scopes"].items():
        print(f"[{scope}]")
        for name, r in sorted(rows.items(), key=lambda kv: kv[1]["ppl"]):
            ci = f"  vs native x{r['ratio_vs_native']:.4f} [{r['ratio_ci95'][0]:.4f}, {r['ratio_ci95'][1]:.4f}]" if "ratio_vs_native" in r else ""
            print(f"  {name:48s} PPL {r['ppl']:.4f}  n {r['n_pred']}{ci}")
    return res


def main() -> int:
    global OUT
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=("prepare", "run", "report"))
    ap.add_argument("--runner", choices=("native",))
    ap.add_argument("--fast", action="store_true", help="native only: --fast-prefill path")
    ap.add_argument("--gguf", type=Path)
    ap.add_argument("--mlx", type=Path)
    ap.add_argument("--ecqf", type=Path, help="native only: score another .ecqf (e.g. a requantized v2 build)")
    ap.add_argument("--tokenizer-dir", type=Path, help="override tokenizer directory (e.g. for Qwen3.5-9B)")
    ap.add_argument("--out-dir", type=Path, help="override output directory for result JSONs")
    ap.add_argument("--scope", choices=("full", "slice"), default="full")
    a = ap.parse_args()
    if a.out_dir:
        OUT = a.out_dir.resolve()
    if a.cmd == "prepare":
        print(json.dumps(prepare(), indent=1))
    elif a.cmd == "report":
        report()
    elif a.runner == "native":
        run_native(a.scope, a.fast, a.ecqf.resolve() if a.ecqf else None, a.tokenizer_dir.resolve() if a.tokenizer_dir else None)
    elif a.gguf:
        run_gguf(a.gguf.resolve(), a.scope)
    elif a.mlx:
        run_mlx(a.mlx.resolve(), a.scope)
    else:
        ap.error("run needs --runner native, --gguf PATH or --mlx DIR")
    return 0


if __name__ == "__main__":
    sys.exit(main())
