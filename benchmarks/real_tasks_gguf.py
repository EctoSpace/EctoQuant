#!/usr/bin/env python3
"""Run the exact real_tasks.py HumanEval (164) and GSM8K (200) items against a GGUF via llama-server.

Uses the exact chat template, greedy decoding (temperature=0, top_k=1), item selection, sandboxed test runner,
and numeric answer extractor from benchmarks/real_tasks.py, so GGUF and EctoQuant rows are directly paired.
"""

from __future__ import annotations

import argparse
import json
import os
import socket
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import real_tasks as rt  # noqa: E402


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def wait_ready(port: int, proc: subprocess.Popen, timeout: float = 120.0) -> None:
    t0 = time.perf_counter()
    url = f"http://127.0.0.1:{port}/health"
    while time.perf_counter() - t0 < timeout:
        if proc.poll() is not None:
            raise RuntimeError(f"llama-server exited early with code {proc.returncode}")
        try:
            with urllib.request.urlopen(url, timeout=2.0) as r:
                if r.status == 200:
                    return
        except Exception:
            time.sleep(0.5)
    raise RuntimeError("llama-server did not become ready in time")


def complete(port: int, prompt: str, max_new: int) -> dict:
    body = json.dumps({
        "prompt": rt.chat(prompt),
        "n_predict": max_new,
        "temperature": 0.0,
        "top_k": 1,
        "top_p": 1.0,
        "repeat_penalty": 1.0,
        "stop": ["<|im_end|>", "<|endoftext|>"],
        "cache_prompt": False,
    }).encode("utf-8")
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}/completion",
        data=body,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=600.0) as r:
        d = json.loads(r.read().decode("utf-8"))
    elapsed = time.perf_counter() - t0
    timings = d.get("timings") or {}
    text = d.get("content", "")
    n_tok = int(d.get("tokens_predicted", timings.get("predicted_n", 0)))
    tok_s = float(timings.get("predicted_per_second", n_tok / max(elapsed, 1e-6)))
    ft_s = float(timings.get("prompt_ms", 0.0)) / 1000.0
    stopped_eos = bool(d.get("stopped_eos") or d.get("stopped_word"))
    return {
        "text": text,
        "new_tokens": n_tok,
        "truncated": (n_tok >= max_new) and not stopped_eos,
        "decode_tok_per_s": tok_s,
        "first_token_seconds": ft_s,
    }


def score_item(port: int, suite: str, it: dict) -> dict:
    if suite == "gsm8k":
        g = complete(port, it["prompt"], 512)
        ans = rt.last_number(g["text"])
        return {
            "id": it["id"], "group": it["group"], "gold": it["gold"],
            "answer": ans, "correct": ans == it["gold"],
            "new_tokens": g["new_tokens"], "truncated": g["truncated"],
            "decode_tok_per_s": g["decode_tok_per_s"],
            "first_token_seconds": g["first_token_seconds"],
            "text": g["text"],
        }
    if suite == "humaneval":
        g = complete(port, it["prompt"], 1024)
        ok, err = rt.run_tests(rt.extract_code(g["text"], it), it["test"], it["entry_point"])
        return {
            "id": it["id"], "group": it["group"],
            "correct": ok, "error": None if ok else err,
            "new_tokens": g["new_tokens"], "truncated": g["truncated"],
            "decode_tok_per_s": g["decode_tok_per_s"],
            "first_token_seconds": g["first_token_seconds"],
            "text": g["text"],
        }
    raise ValueError(f"unsupported suite: {suite}")


def summarize_gguf(suite: str, rows: list[dict]) -> dict:
    import numpy as np

    acc = [float(r["correct"]) for r in rows]
    return {
        "suite": suite,
        "items": len(rows),
        "accuracy": sum(acc) / len(acc),
        "accuracy_ci95": rt.boot_ci(acc),
        "truncated": sum(r["truncated"] for r in rows) / len(rows),
        "median_decode_tok_per_s": float(np.median([r["decode_tok_per_s"] for r in rows])),
        "median_new_tokens": float(np.median([r["new_tokens"] for r in rows])),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--gguf", type=Path, required=True)
    ap.add_argument("--suite", choices=("gsm8k", "humaneval"), required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--llama-server", default="/opt/homebrew/bin/llama-server")
    ap.add_argument("--ctx", type=int, default=4096)
    ap.add_argument("--limit", type=int)
    a = ap.parse_args()

    out_dir = a.out.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    prog = out_dir / f"{a.suite}.progress.jsonl"
    items = rt.ITEMS[a.suite]()
    if a.limit:
        items = items[:: max(1, len(items) // a.limit)][: a.limit]
    done = {}
    if prog.exists():
        for ln in prog.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                r = json.loads(ln)
                done[r["id"]] = r

    port = free_port()
    cmd = [
        a.llama_server, "-m", str(a.gguf.resolve()),
        "--host", "127.0.0.1", "--port", str(port),
        "-c", str(a.ctx), "-ngl", "99", "--no-warmup",
    ]
    log_f = open(out_dir / f"{a.suite}.server.log", "w", encoding="utf-8")
    proc = subprocess.Popen(cmd, stdout=log_f, stderr=subprocess.STDOUT)
    t0 = time.perf_counter()
    try:
        wait_ready(port, proc)
        with open(prog, "a", encoding="utf-8") as pf:
            for i, it in enumerate(items):
                if it["id"] in done:
                    continue
                r = score_item(port, a.suite, it)
                done[it["id"]] = r
                pf.write(json.dumps(r, ensure_ascii=False) + "\n")
                pf.flush()
                if i % 25 == 0 or i == len(items) - 1:
                    n = len(done)
                    print(f"  [gguf] {a.suite} {i + 1}/{len(items)}  acc {sum(x['correct'] for x in done.values()) / n:.3f}  {time.perf_counter() - t0:.0f} s", flush=True)
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except Exception:
            proc.kill()
        log_f.close()

    rows = [done[it["id"]] for it in items]
    res = {
        "model": a.gguf.name,
        "runner": "llama-server",
        "dataset": rt.REVISIONS.get(a.suite),
        "seed": rt.SEED,
        "limit": a.limit,
        "seconds": time.perf_counter() - t0,
        "summary": summarize_gguf(a.suite, rows),
        "rows": rows,
    }
    rt.save(out_dir / (f"{a.suite}.json" if not a.limit else f"{a.suite}.limit{a.limit}.json"), res)
    print(json.dumps(res["summary"], indent=1, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
