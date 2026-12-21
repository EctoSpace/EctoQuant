#!/usr/bin/env python3
"""Fair baselines: is EctoQuant on the size / speed / quality Pareto front, or is it only a smaller file?

The M3 benchmark compares a 13.1 GiB .ecqf against a 16.5 GiB Q4_K_XL GGUF. Decode is memory-bound, so a smaller
file is faster by default. This script measures, on the same prompts:

  * EctoQuant native (exact prefill, and --fast-prefill for first-token latency),
  * llama.cpp GGUFs (a same-size one; the larger Q4_K_XL from M3 in a control session of its own),
  * a stock mlx-lm model (for example the 4-bit MLX build), through benchmarks/mlx_baseline.py.

Disk is tight, so baselines are measured in SESSIONS: download one baseline, run one session (native, native fast
prefill and the new baseline, interleaved with a rotating order), delete it, next. Every baseline is compared with
the native runs of its OWN session. Each run is appended to the session's runs.jsonl as soon as it finishes, with
the fraction of its weight file resident before the run. Quality comes from benchmarks/wikitext_full_ppl.py.

Use --cooldown 60. Without idle time, about 20 minutes of back-to-back GPU load throttles this machine, and it slows
llama.cpp more than native (native / Q4_K_XL goes from 1.11 to 1.29), so a session without cool-down measures
sustained throttled performance, not the burst performance of a single request.

Unified memory (the same definition for every runner):
  peak physical footprint of the process (/usr/bin/time -l "peak memory footprint": anonymous, Metal and other
  private memory) + the weight-file pages resident in memory right after the run (mincore over a read-only map of
  the weight file), the latter only for runners that MAP their weights (native, llama.cpp). A runner that copies
  weights into its own buffers (MLX) already has them in its footprint. The warm-up runs record max RSS next to it
  as a cross-check.

  python3 -B benchmarks/fair_baselines.py --session control_q4_cool --cooldown 60 --repeats 2 --gguf PATH/Q4_K_XL.gguf
  python3 -B benchmarks/fair_baselines.py --session iq4xs_cool --cooldown 60 --gguf models/baselines/SAME_SIZE.gguf
  python3 -B benchmarks/fair_baselines.py --session mlx4_cool --cooldown 60 --mlx models/baselines/DIR
  python3 -B benchmarks/fair_baselines.py --report       # merge sessions + PPL into reports/fair_baselines.md
  python3 -B benchmarks/fair_baselines.py --self-test    # verdict logic, needs no model

Runs serially, never two models at once.
"""

from __future__ import annotations

import argparse
import ctypes
import json
import os
import re
import statistics
import struct
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "benchmarks"))
import run_benchmark as rb  # noqa: E402

PROMPTS = [
    rb.PROMPT,
    "Explain in plain language why the sky is blue and sunsets are red, in about 150 words.",
    "Write a short step-by-step guide to creating a Python virtual environment and installing a package into it.",
]
ECQ, ECQ_FAST = "ectoquant_native", "ectoquant_native_fast_prefill"
BASE = ROOT / "reports/fair_baselines"
SIZE_TIE, SPEED_TIE_MIN = 0.03, 0.02


def slug(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9]+", "_", name).strip("_")[:48]


# ---------------------------------------------------------------- sizes and memory
def text_weight_bytes(d: Path) -> int:
    """Bytes of the tensors an mlx-lm text model actually loads: skips the vision tower and MTP head, which
    mlx-lm's qwen3_5 sanitize() drops."""
    total = 0
    for f in sorted(d.glob("*.safetensors")):
        with open(f, "rb") as fh:
            n = struct.unpack("<Q", fh.read(8))[0]
            hdr = json.loads(fh.read(n))
        for k, v in hdr.items():
            if k == "__metadata__" or k.startswith(("vision_tower", "model.visual")) or "mtp." in k:
                continue
            total += v["data_offsets"][1] - v["data_offsets"][0]
    return total


def weights_files(kind: str, path: Path) -> list[Path]:
    return sorted(path.glob("*.safetensors")) if kind == "mlx" else [path]


def size_gib(kind: str, path: Path) -> float:
    return (text_weight_bytes(path) if kind == "mlx" else path.stat().st_size) / 2**30


_libc = ctypes.CDLL(None, use_errno=True)
_libc.mmap.restype = ctypes.c_void_p
_libc.mmap.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_longlong]
_libc.munmap.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
_libc.mincore.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_char_p]


def resident_gib(files: list[Path]) -> float:
    """Pages of these files currently in memory (page cache), via mincore over a fresh read-only map."""
    page, total = os.sysconf("SC_PAGE_SIZE"), 0
    for f in files:
        size = f.stat().st_size
        fd = os.open(f, os.O_RDONLY)
        try:
            addr = _libc.mmap(None, size, 1, 1, fd, 0)  # PROT_READ, MAP_SHARED
            if addr in (None, ctypes.c_void_p(-1).value):
                raise OSError(ctypes.get_errno(), "mmap failed")
            vec = ctypes.create_string_buffer((size + page - 1) // page)
            if _libc.mincore(addr, size, vec) != 0:
                raise OSError(ctypes.get_errno(), "mincore failed")
            total += sum(1 for b in vec.raw if b & 1) * page
            _libc.munmap(addr, size)
        finally:
            os.close(fd)
    return total / 2**30


# ---------------------------------------------------------------- runners
def run_mlx(mlx: Path, n: int, ids_file: Path, out: Path, tag: str) -> dict:
    j = out / f"mlx_{tag}.json"
    rc, mem, so, se = rb.time_l([sys.executable, "-B", "benchmarks/mlx_baseline.py", "gen", "--model", str(mlx), "--ids-file", str(ids_file),
                                 "--max-tokens", str(n), "--json", str(j)], out / f"mlx_{tag}.log")
    if rc != 0:
        raise RuntimeError(se[-2000:])
    d = json.loads(j.read_text())
    j.write_text(rb.sanitize(j.read_text()), encoding="utf-8")
    return {**d, **mem}


def with_memory(r: dict, kind: str, path: Path) -> dict:
    res = resident_gib(weights_files(kind, path))
    fp = r.get("peak_footprint_gib")
    # native and llama.cpp map their weight files. For MLX it is measured, not assumed: a footprint well below the
    # weight size means the weights are file-backed (mapped) and must be added, as for the others.
    maps = kind in ("native", "gguf") or (fp is not None and fp < 0.5 * size_gib(kind, path))
    r.update({"weights_file_resident_gib": res, "maps_weights": maps,
              "unified_memory_gib": None if fp is None else fp + (res if maps else 0.0)})
    return r


def make_runners(out: Path, ggufs: list[Path], mlx: Path | None) -> dict:
    model = ROOT / rb.MODEL
    runners = {ECQ: ("native", model, lambda n, tag, pf, idf: rb.run_native(n, out, tag)),
               ECQ_FAST: ("native", model, lambda n, tag, pf, idf: rb.run_native(n, out, tag, fast=True))}
    for g in ggufs:
        runners[f"gguf:{g.name}"] = ("gguf", g, lambda n, tag, pf, idf, g=g: rb.run_llama(g, n, pf, out, f"{slug(g.name)}_{tag}"))
    if mlx:
        runners[f"mlx:{mlx.name}"] = ("mlx", mlx, lambda n, tag, pf, idf: run_mlx(mlx, n, idf, out, tag))
    return runners


def session(a, ggufs: list[Path], mlx: Path | None) -> dict:
    from transformers import AutoTokenizer

    out = BASE / "sessions" / a.session
    out.mkdir(parents=True, exist_ok=True)
    runs_f = out / "runs.jsonl"
    runs_f.write_text("")
    tok = AutoTokenizer.from_pretrained(str(ROOT / rb.TOKDIR), local_files_only=True)
    runners = make_runners(out, ggufs, mlx)
    names = list(runners)
    sizes = {k: size_gib(kind, p) for k, (kind, p, _) in runners.items()}
    warm, runs, step = {}, {k: [] for k in names}, 0
    for pi, prompt in enumerate(PROMPTS):
        rb.PROMPT = prompt  # run_native and chat_text read the module global
        text = rb.chat_text()
        pf, idf = out / f"prompt{pi}.txt", out / f"prompt{pi}_ids.txt"
        pf.write_text(text, encoding="utf-8")
        idf.write_text(" ".join(map(str, tok(text, add_special_tokens=False)["input_ids"])))
        if pi == 0:
            for k in names:  # one unmeasured warm-up per runner; its memory numbers are the cross-check
                kind, p, fn = runners[k]
                w = with_memory(fn(8, "warmup", pf, idf), kind, p)
                warm[k] = {x: w.get(x) for x in ("max_rss_gib", "peak_footprint_gib", "weights_file_resident_gib", "maps_weights",
                                                 "unified_memory_gib", "memory_gib", "weights_resident_gib", "mlx_peak_memory_gb")}
                print(f"  warm-up {k:44s} " + "  ".join(f"{x} {v:.2f}" for x, v in warm[k].items() if isinstance(v, float)), flush=True)
        for i in range(a.repeats):
            order = names[step % len(names):] + names[:step % len(names)]  # rotate so no runner always goes first
            step += 1
            for k in order:
                kind, p, fn = runners[k]
                if a.cooldown:
                    time.sleep(a.cooldown)
                before = resident_gib(weights_files(kind, p))  # proves (or disproves) that the run started warm
                r = with_memory(fn(a.max_tokens, f"p{pi}_r{i}", pf, idf), kind, p)
                r.update({"runner": k, "prompt_index": pi, "repeat": i, "weights_file_resident_before_gib": before,
                          "weights_file_fraction_before": before / (sum(f.stat().st_size for f in weights_files(kind, p)) / 2**30)})
                runs[k].append(r)
                with open(runs_f, "a", encoding="utf-8") as fh:
                    fh.write(rb.sanitize(json.dumps({x: v for x, v in r.items() if x not in ("text", "output_ids")})) + "\n")
                print(f"  prompt {pi} repeat {i} {k:44s} ttft {r['first_token_seconds']:.3f} s  decode {r['decode_tok_per_s']:.2f} tok/s  "
                      f"unified {r["unified_memory_gib"]:.2f} GiB  resident before {r["weights_file_fraction_before"]:.0%}", flush=True)
    ptoks = {k: sorted({(r["prompt_index"], r["prompt_tokens"]) for r in rs}) for k, rs in runs.items()}
    nat = [r["output_ids"] for r in runs[ECQ] if r["prompt_index"] == 0]
    hw = subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True, text=True).stdout.strip()
    import platform

    rec = {"session": a.session, "date": time.strftime("%Y-%m-%d %H:%M"), "machine": hw, "macos": platform.mac_ver()[0],
           "prompts": PROMPTS, "repeats": a.repeats, "max_tokens": a.max_tokens, "cooldown_s": a.cooldown, "sizes_gib": sizes,
           "kinds": {k: runners[k][0] for k in names}, "warmup_memory": warm, "prompt_tokens": ptoks,
           "prompt_tokens_equal": len({tuple(v) for v in ptoks.values()}) == 1,
           "native_outputs_identical_across_repeats": all(x == nat[0] for x in nat),
           "samples": {k: rs[0].get("text", "")[:600] for k, rs in runs.items()},
           "runs": {k: [{x: v for x, v in r.items() if x not in ("text", "output_ids")} for r in rs] for k, rs in runs.items()}}
    (out / "session.json").write_text(rb.sanitize(json.dumps(rec, indent=1)), encoding="utf-8")
    print(f"session {a.session} written; prompt tokens equal across runners: {rec['prompt_tokens_equal']}")
    return rec


# ---------------------------------------------------------------- merge and verdict
def med(rs: list[dict], key: str):
    v = [r[key] for r in rs if r.get(key) is not None]
    return statistics.median(v) if v else None


def speed_band(rs: list[dict]) -> float:
    """Run-to-run decode spread of native exact in this session: median over prompts of (max - min) / median."""
    by = {}
    for r in rs:
        by.setdefault(r["prompt_index"], []).append(r["decode_tok_per_s"])
    spreads = [(max(v) - min(v)) / statistics.median(v) for v in by.values() if len(v) > 1]
    return max(SPEED_TIE_MIN, statistics.median(spreads) if spreads else 0.0)


def compare(e: dict, b: dict, band: float) -> dict:
    """EctoQuant (e) vs one baseline (b): better / tie / worse per axis, from EctoQuant's side."""
    out = {}
    s = (b["weights_gib"] - e["weights_gib"]) / b["weights_gib"]
    out["size"] = "tie" if abs(s) <= SIZE_TIE else ("better" if s > 0 else "worse")
    t = (e["decode_tok_per_s"] - b["decode_tok_per_s"]) / b["decode_tok_per_s"]
    out["decode speed"] = "tie" if abs(t) <= band else ("better" if t > 0 else "worse")
    q = b.get("ppl_ratio_vs_native_ci")
    if q is None:
        out["quality"] = "unknown"
    else:
        lo, hi = q
        out["quality"] = "tie" if lo <= 1.0 <= hi else ("better" if lo > 1.0 else "worse")
    return out


def verdict(cmp: dict) -> str:
    if "unknown" in cmp.values():
        return "incomplete"
    better = [k for k, v in cmp.items() if v == "better"]
    worse = [k for k, v in cmp.items() if v == "worse"]
    if not better and worse:
        return "DOMINATES EctoQuant (EctoQuant better on nothing, worse on " + ", ".join(worse) + ")"
    if not better and not worse:
        return "equivalent (tie on all three)"
    return "EctoQuant better on " + ", ".join(better) + ("; worse on " + ", ".join(worse) if worse else "") + \
        ("; tie on " + ", ".join(k for k, v in cmp.items() if v == "tie") if "tie" in cmp.values() else "")


def build(sessions: list[dict], ppl: dict) -> dict:
    full = ppl.get("scopes", {}).get("full", {})
    sl = ppl.get("scopes", {}).get("slice", {})
    rows, verd, dominated, complete = [], {}, False, True
    for s in sessions:
        band = speed_band(s["runs"][ECQ])
        srows = {}
        for k, rs in s["runs"].items():
            tps, size = med(rs, "decode_tok_per_s"), s["sizes_gib"][k]
            srows[k] = {"session": s["session"], "runner": k, "weights_gib": size, "decode_tok_per_s": tps, "gib_per_s": tps * size,
                        "decode_min": min(r["decode_tok_per_s"] for r in rs), "decode_max": max(r["decode_tok_per_s"] for r in rs),
                        "first_token_seconds": med(rs, "first_token_seconds"), "unified_memory_gib": med(rs, "unified_memory_gib"),
                        "max_rss_gib": med(rs, "max_rss_gib"), "cooldown_s": s.get("cooldown_s", 0.0), "resident_before_min": min((r["weights_file_fraction_before"] for r in rs if "weights_file_fraction_before" in r), default=None), "ppl_full": full.get(k, {}).get("ppl"),
                        "ppl_full_measured_for_this_runner": k in full, "ppl_slice": sl.get(k, {}).get("ppl"),
                        "ppl_ratio_vs_native": full.get(k, {}).get("ratio_vs_native"),
                        "ppl_ratio_vs_native_ci": full.get(k, {}).get("ratio_ci95"), "speed_tie_band": band}
        nat = {(r["prompt_index"], r["repeat"]): r["decode_tok_per_s"] for r in s["runs"][ECQ]}
        for k, r in srows.items():
            if k not in (ECQ, ECQ_FAST):
                pr = sorted(nat[(x["prompt_index"], x["repeat"])] / x["decode_tok_per_s"] for x in s["runs"][k])
                r["paired_native_speedup"] = {"median": statistics.median(pr), "min": pr[0], "max": pr[-1], "rounds": len(pr)}
                c = compare(srows[ECQ], r, band)
                v = verdict(c)
                r["axes"], r["verdict"] = c, v
                verd[f"{s['session']}/{k}"] = v
                dominated |= v.startswith("DOMINATES")
                complete &= v != "incomplete"
            rows.append(r)
    front = False if dominated else (True if complete else None)
    return {"rows": rows, "verdicts": verd, "ectoquant_on_pareto_front": front}


def render(res: dict, sessions: list[dict], ppl: dict) -> str:
    f = lambda v, n=2: "n/a" if v is None else f"{v:.{n}f}"  # noqa: E731
    proto = ppl.get("protocol", {})
    lines = ["# Fair baselines: size, speed, memory and quality", "",
             "Generated by `benchmarks/fair_baselines.py --report` from the session runs and `benchmarks/wikitext_full_ppl.py`.", "",
             "## Speed and memory (per session, interleaved, greedy)", "",
             "Each session ran EctoQuant native, native with `--fast-prefill` and one baseline, "
             f"{len(PROMPTS)} prompts x repeats, rotating order, with the idle cool-down listed per session before every run. "
             "Every run started with its weight file fully resident unless noted. A baseline is compared with the native runs of its own "
             "session.", "",
             "| session | runner | weights GiB | decode tok/s median (min to max) | GiB/s | first token s | unified memory GiB | max RSS GiB | cool-down s | weights resident before run (min) |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    for r in res["rows"]:
        lines.append(f"| {r['session']} | {r['runner']} | {f(r['weights_gib'])} | {f(r['decode_tok_per_s'])} ({f(r['decode_min'])} to {f(r['decode_max'])}) | "
                     f"{f(r['gib_per_s'], 1)} | {f(r['first_token_seconds'], 3)} | {f(r['unified_memory_gib'])} | {f(r['max_rss_gib'])} | {r['cooldown_s']:.0f} | {'n/a' if r['resident_before_min'] is None else format(r['resident_before_min'], '.0%')} |")
    lines += ["", "## Quality: WikiText-2 perplexity", "",
              f"Full test split: {proto.get('rows_kept', '?')} of {proto.get('rows_total', '?')} rows (upstream filter: rows under 40 chars dropped), "
              f"{proto.get('ids', '?')} ids, {proto.get('windows', '?')} independent windows of 512, {proto.get('predictions', '?')} predictions. "
              "Slice: upstream's first 1024 ids (1022 predictions), the M3 number. Ratio = PPL(runner) / PPL(EctoQuant native), "
              "95% paired bootstrap over windows.", "",
              "| runner | PPL full split | ratio vs native [95% CI] | PPL slice (1022) |", "|---|---|---|---|"]
    full, sl = ppl.get("scopes", {}).get("full", {}), ppl.get("scopes", {}).get("slice", {})
    for k in sorted(set(full) | set(sl), key=lambda k: full.get(k, {}).get("ppl", 1e9)):
        q = full.get(k, {})
        ci = f"x{q['ratio_vs_native']:.4f} [{q['ratio_ci95'][0]:.4f}, {q['ratio_ci95'][1]:.4f}]" if "ratio_vs_native" in q else ("(reference)" if k == ECQ else "")
        lines.append(f"| {k} | {f(q.get('ppl'), 4)} | {ci} | {f(sl.get(k, {}).get('ppl'), 4)} |")
    lines += ["", "## Verdict per baseline", "",
              f"Tie bands: size within {SIZE_TIE:.0%}; decode speed within the larger of {SPEED_TIE_MIN:.0%} and native's own run-to-run spread "
              "in that session; quality when the 95% interval of the PPL ratio contains 1.", "",
              "Paired speedup = native decode tok/s / baseline decode tok/s in the same round (same prompt and repeat, run back to back), "
              "median (min to max) over all rounds.", "",
              "| session / baseline | size | decode speed | paired native speedup | quality | verdict |", "|---|---|---|---|---|---|"]
    for r in res["rows"]:
        if "axes" in r:
            ax, ps = r["axes"], r["paired_native_speedup"]
            lines.append(f"| {r['session']} / {r['runner']} | {ax['size']} | {ax['decode speed']} | x{ps['median']:.3f} ({ps['min']:.3f} to {ps['max']:.3f}) | "
                         f"{ax['quality']} | {r['verdict']} |")
    lines += ["", "**Pareto front (size, decode speed, PPL):** " + {
        True: "EctoQuant is ON the front: no baseline measured here is at least as good on all three and better on one.",
        False: "EctoQuant is NOT on the front: at least one baseline dominates it.",
        None: "undecided, some measurements are missing."}[res["ectoquant_on_pareto_front"]], "",
        "## Unified memory cross-check (warm-up runs)", "",
        "Unified memory = peak physical footprint + weight-file pages resident after the run, the latter only for runners that map "
        "their weights (native, llama.cpp; for MLX it is decided from the measurement: a footprint under half the weight size would mean "
        "mapped weights). MLX's footprint exceeds its weight size, so it copies the weights into its own buffers and they are already "
        "counted; its own peak-memory report (engine-reported column, GB) agrees.", "",
        "| session | runner | peak footprint GiB | weight file resident GiB | maps weights | unified GiB | max RSS GiB | engine-reported GiB |",
        "|---|---|---|---|---|---|---|---|"]
    for s in sessions:
        for k, w in s["warmup_memory"].items():
            eng = w.get("memory_gib") if k.startswith("ectoquant") else w.get("mlx_peak_memory_gb")
            lines.append(f"| {s['session']} | {k} | {f(w.get('peak_footprint_gib'))} | {f(w.get('weights_file_resident_gib'))} | {w.get('maps_weights')} | "
                         f"{f(w.get('unified_memory_gib'))} | {f(w.get('max_rss_gib'))} | {f(eng)} |")
    lines += ["", "## Notes", "",
              "- GiB/s = decode tok/s x weights GiB. It removes the advantage a smaller file gets for free in memory-bound decode.",
              "- MLX weights GiB counts only the tensors mlx-lm loads (the vision tower and MTP head in the safetensors are skipped).",
              "- First-token time is not measured identically: native = engine clock to first token; llama.cpp = its prompt eval time; "
              "MLX = call to first streamed token after load.",
              "- Prompt token counts equal across runners in every session: " + str(all(s["prompt_tokens_equal"] for s in sessions)) + ".",
              "- The PPL protocol (512-token windows, no overlap, filtered rows) extends upstream's v2 slice; it is not the literature "
              "protocol, so only rows of this table compare with each other.", ""]
    return "\n".join(lines)


def report() -> int:
    sessions = [json.loads(p.read_text()) for p in sorted((BASE / "sessions").glob("*/session.json"))]
    pf = BASE / "ppl/summary.json"
    ppl = json.loads(pf.read_text()) if pf.exists() else {}
    if not sessions:
        raise SystemExit("no sessions yet")
    res = build(sessions, ppl)
    (BASE / "results.json").write_text(rb.sanitize(json.dumps({**res, "ppl": ppl, "sessions": [s["session"] for s in sessions]}, indent=1)),
                                       encoding="utf-8")
    md = render(res, sessions, ppl)
    (ROOT / "reports/fair_baselines.md").write_text(rb.sanitize(md), encoding="utf-8")
    print(md)
    return 0


def self_test() -> int:
    nat = [{"decode_tok_per_s": v, "prompt_index": i // 3} for i, v in enumerate([13.4, 13.5, 13.3, 13.6, 13.4, 13.5, 13.2, 13.4, 13.3])]
    e = {"weights_gib": 13.12, "decode_tok_per_s": 13.4}
    band = speed_band(nat)
    assert abs(band - 0.02) < 1e-12, band  # spreads are all under 2%, so the floor applies
    same = {"weights_gib": 13.37, "decode_tok_per_s": 14.2, "ppl_ratio_vs_native_ci": [0.95, 0.97]}
    c = compare(e, same, band)
    assert c == {"size": "tie", "decode speed": "worse", "quality": "worse"} and verdict(c).startswith("DOMINATES"), (c, verdict(c))
    big = {"weights_gib": 16.45, "decode_tok_per_s": 12.1, "ppl_ratio_vs_native_ci": [0.94, 0.96]}
    c = compare(e, big, band)
    assert c == {"size": "better", "decode speed": "better", "quality": "worse"}, c
    assert verdict(c) == "EctoQuant better on size, decode speed; worse on quality", verdict(c)
    tie = {"weights_gib": 13.0, "decode_tok_per_s": 13.5, "ppl_ratio_vs_native_ci": [0.99, 1.01]}
    assert verdict(compare(e, tie, band)) == "equivalent (tie on all three)"
    assert verdict(compare(e, {"weights_gib": 13.0, "decode_tok_per_s": 13.5}, band)) == "incomplete"
    assert size_gib("gguf", Path(__file__)) > 0 and resident_gib([Path(__file__)]) > 0
    print("self-test OK")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--session", help="session name (one per downloaded baseline)")
    ap.add_argument("--gguf", type=Path, action="append", default=[], help="llama.cpp GGUF (repeat for several)")
    ap.add_argument("--mlx", type=Path, help="local mlx-lm model directory")
    ap.add_argument("--max-tokens", type=int, default=256)
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--cooldown", type=float, default=0.0, help="idle seconds before every measured run (thermal control)")
    ap.add_argument("--report", action="store_true")
    ap.add_argument("--self-test", action="store_true")
    a = ap.parse_args()
    if a.self_test:
        return self_test()
    if a.report:
        return report()
    if not a.session or not (a.gguf or a.mlx):
        ap.error("give --session and at least one --gguf or --mlx (or --report / --self-test)")
    ggufs = [g.resolve() for g in a.gguf]
    for g in ggufs:
        if not g.is_file():
            ap.error(f"no such GGUF: {g}")
    mlx = a.mlx.resolve() if a.mlx else None
    if mlx and not mlx.is_dir():
        ap.error("--mlx must be a local model directory (its size is measured)")
    if len({g.name for g in ggufs}) != len(ggufs):
        ap.error("GGUF file names must be unique")
    session(a, ggufs, mlx)
    return 0


if __name__ == "__main__":
    sys.exit(main())
