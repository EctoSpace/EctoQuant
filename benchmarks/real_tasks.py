#!/usr/bin/env python3
"""Real-task evaluation of an .ecqf with the native runner: the things people use a local model for, not WikiText.

Every suite runs in one process through libectoquant (greedy, chat template in non-thinking mode, as `ectoquant run`
applies it). Items are drawn once with a fixed seed from pinned dataset revisions and saved with the results, so any
other runner can be scored on exactly the same items later.

Suites (dataset, metric users see, plus a sensitive paired metric that can detect small quality changes):
  mmlu_pro     TIGER-Lab/MMLU-Pro test, 1,000 questions stratified by category, 10 options, answer letter only.
               accuracy (model's first token == gold letter); exact log p(gold letter); NLL of the prompt text.
  global_mmlu  CohereLabs/Global-MMLU test, the same 150 questions in de, es, zh, ja, ar (750), 4 options.
               accuracy; log p(gold letter); NLL of the prompt (one English instruction line, then the
               question and options in the language: rare tokens, non-English text).
  gsm8k        openai/gsm8k test, 200 word problems, worked answer ending in "The answer is N", up to 512 tokens.
               exact match of the final number; truncation rate; NLL of the reference solution (teacher-forced).
  humaneval    openai/openai_humaneval, all 164 problems, the function in a ```python block, up to 1,024 tokens.
               pass@1 (tests executed in a sandboxed subprocess: python3 -I, no network, 15 s timeout); NLL of the
               canonical solution after the prompt (raw text).
  longctx      passkey retrieval: a 5-digit key hidden at 5 depths in 4k, 8k and 16k tokens of WikiText text.
               retrieval rate, prefill tok/s and time to first token per length. A capability and speed check.

Generation suites (gsm8k, humaneval, longctx) can load the MTP head (--mtp): output is token-identical to plain
decoding, so it only makes them faster, and it records decode speed and draft acceptance per task type.

Pass rules for comparing a variant file against v2 (fixed 2026-12-04, before any variant was scored on these suites):
  * per-token NLL ratio (paired, exp of the mean per-token difference) on each text domain (gsm8k reference
    solutions, humaneval canonical solutions, mmlu_pro prompts, global_mmlu question text pooled) <= 1.003;
  * no suite with a significant accuracy loss (paired bootstrap 95% interval of the accuracy difference entirely
    below 0).
Finding after the first scoring (2026-12-04): the prompt NLL of mmlu_pro and global_mmlu is measured inside a user
turn, where this chat model expects the turn to end or to be a question (ordinary text costs 7 to 15 nats per token
there; native logits match the MLX reference at those positions, see python/tests/m3_compare.py). That metric is
dominated by noise and is NOT a quality signal; it is still recorded, but comparisons use raw-text NLL of the same
questions instead (experiments/embed4/embed4_check.py rawtext). The GSM8K and HumanEval reference NLLs are valid
(assistant turn and raw code).

  python3 -B benchmarks/real_tasks.py check --model models/qwen3.8-27b-v2.ecqf --mtp models/qwen3.8-27b-v2.mtp.ecqf
  python3 -B benchmarks/real_tasks.py run --suite mmlu_pro --model models/qwen3.8-27b-v2.ecqf [--limit 5]
  python3 -B benchmarks/real_tasks.py run --suite gsm8k --model ... --mtp ...
  python3 -B benchmarks/real_tasks.py compare --base reports/real_tasks/qwen3.8-27b-v2 --other DIR
"""

from __future__ import annotations

import argparse
import ctypes
import json
import math
import os
import random
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.dont_write_bytecode = True
DATA = HERE / "data"
TOKDIR = ROOT / "sidecars/qwen3.8-27b"
DYLIB = ROOT / "native/build/libectoquant.dylib"
OUT_ROOT = ROOT / "reports/real_tasks"
EOS = (248046, 248044)
REVISIONS = {"mmlu_pro": ("TIGER-Lab/MMLU-Pro", "b189ec765aa7ed75c8acfea42df31fdae71f97be"),
             "global_mmlu": ("CohereLabs/Global-MMLU", "0e619dbeb34206cd48705a1a0ea7fb21cae09993"),
             "gsm8k": ("openai/gsm8k", "740312add88f781978c0658806c59bc2815b9866"),
             "humaneval": ("openai/openai_humaneval", "7dce6050a7d6d172f3cc5c32aa97f52fa1a2e544")}
LANGS = ("de", "es", "zh", "ja", "ar")
LETTERS = "ABCDEFGHIJ"
SEED = 20261204


def chat(content: str) -> str:
    return f"<|im_start|>user\n{content}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"


def tokenizer(tokdir: Path | None = None):
    from tokenizers import Tokenizer

    return Tokenizer.from_file(str((tokdir or TOKDIR) / "tokenizer.json"))


def save(p: Path, obj) -> None:
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(obj, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")


# ----------------------------------------------------------------------------------------------- items


def items_mmlu_pro() -> list[dict]:
    import pandas as pd

    df = pd.read_parquet(DATA / "mmlu_pro/data/test-00000-of-00001.parquet")
    rng = np.random.default_rng(SEED)
    cats = sorted(df["category"].unique())
    per = {c: 1000 // len(cats) + (1 if i < 1000 % len(cats) else 0) for i, c in enumerate(cats)}
    out = []
    for c in cats:
        sub = df[df["category"] == c]
        for _, r in sub.iloc[np.sort(rng.choice(len(sub), per[c], replace=False))].iterrows():
            opts = list(r["options"])
            body = "\n".join(f"{LETTERS[i]}. {o}" for i, o in enumerate(opts))
            q = (f"The following is a multiple choice question about {c}. Answer with only the letter of the correct "
                 f"option.\n\n{r['question']}\n\n{body}")
            out.append({"id": f"mmlu_pro/{int(r['question_id'])}", "group": c, "prompt": q, "gold": r["answer"], "n_options": len(opts)})
    return out


def items_global_mmlu() -> list[dict]:
    import pandas as pd

    frames = {L: pd.read_parquet(DATA / f"global_mmlu/{L}/test-00000-of-00001.parquet").set_index("sample_id") for L in LANGS}
    common = sorted(set.intersection(*(set(f.index) for f in frames.values())))
    rng = np.random.default_rng(SEED)
    pick = [common[i] for i in np.sort(rng.choice(len(common), 150, replace=False))]
    out = []
    for L in LANGS:
        for sid in pick:
            r = frames[L].loc[sid]
            body = "\n".join(f"{x}. {r['option_' + x.lower()]}" for x in "ABCD")
            q = f"Answer the following multiple choice question with only the letter of the correct option.\n\n{r['question']}\n\n{body}"
            out.append({"id": f"global_mmlu/{L}/{sid}", "group": L, "prompt": q, "gold": r["answer"], "n_options": 4})
    return out


def items_gsm8k() -> list[dict]:
    import pandas as pd

    df = pd.read_parquet(DATA / "gsm8k/main/test-00000-of-00001.parquet")
    rng = np.random.default_rng(SEED)
    out = []
    for i in np.sort(rng.choice(len(df), 200, replace=False)):
        q, a = df.iloc[int(i)]["question"], df.iloc[int(i)]["answer"]
        work, final = a.split("####")
        ref = re.sub(r"<<[^>]*>>", "", work).strip() + f"\nThe answer is {final.strip()}."
        out.append({"id": f"gsm8k/{int(i)}", "group": "gsm8k", "gold": final.strip().replace(",", ""), "reference": ref,
                    "prompt": f"Solve the following problem step by step. End with the line \"The answer is N.\" where N is the final number.\n\n{q}"})
    return out


def items_humaneval() -> list[dict]:
    import pandas as pd

    df = pd.read_parquet(DATA / "humaneval/openai_humaneval/test-00000-of-00001.parquet")
    return [{"id": r["task_id"], "group": "humaneval", "code_prompt": r["prompt"], "canonical": r["canonical_solution"],
             "test": r["test"], "entry_point": r["entry_point"],
             "prompt": f"Complete the following Python function. Reply with the complete function in one ```python code block.\n\n```python\n{r['prompt']}```"}
            for _, r in df.iterrows()]


def items_longctx() -> list[dict]:
    filler = (ROOT / "reports/fair_baselines/ppl_work/full_text.txt").read_text(encoding="utf-8")
    tok = tokenizer()
    fid = tok.encode(filler, add_special_tokens=False).ids
    rng = random.Random(SEED)
    out = []
    for n in (4096, 8192, 16384):
        for depth in (0.05, 0.25, 0.5, 0.75, 0.95):
            key = str(rng.randrange(10000, 99999))
            hay = fid[rng.randrange(0, len(fid) - n): ][: n - 120]
            cut = int(len(hay) * depth)
            text = tok.decode(hay[:cut]) + f"\nThe pass key is {key}. Remember it. The pass key is {key}.\n" + tok.decode(hay[cut:])
            out.append({"id": f"longctx/{n}/{depth}", "group": str(n), "gold": key, "context_tokens": n,
                        "prompt": f"{text}\n\nWhat is the pass key mentioned in the text above? Reply with the number only."})
    return out


ITEMS = {"mmlu_pro": items_mmlu_pro, "global_mmlu": items_global_mmlu, "gsm8k": items_gsm8k, "humaneval": items_humaneval,
         "longctx": items_longctx}


# ----------------------------------------------------------------------------------------------- runner


class Runner:
    def __init__(self, model: Path, mtp: Path | None, max_ctx: int, fast_prefill: bool = False, tokdir: Path | None = None) -> None:
        lib = ctypes.CDLL(str(DYLIB))
        lib.ecq_open.restype = ctypes.c_long
        lib.ecq_open.argtypes = [ctypes.c_char_p, ctypes.c_char_p, ctypes.c_char_p, ctypes.c_long]
        for fn, args in (("ecq_score_ids", [ctypes.c_long, ctypes.c_char_p, ctypes.c_char_p]),
                         ("ecq_load_mtp", [ctypes.c_long, ctypes.c_char_p]),
                         ("ecq_generate", [ctypes.c_long, ctypes.c_char_p, ctypes.c_long, ctypes.c_long, ctypes.c_long, ctypes.c_char_p])):
            getattr(lib, fn).restype = ctypes.c_long
            getattr(lib, fn).argtypes = args
        lib.ecq_last_error.restype = ctypes.c_char_p
        self.lib = lib
        self.h = lib.ecq_open(str(model).encode(), None, str(tokdir or TOKDIR).encode(), max_ctx)
        if self.h < 0:
            raise RuntimeError(lib.ecq_last_error().decode())
        lib.ecq_set_fast_prefill.argtypes = [ctypes.c_long, ctypes.c_long]
        if fast_prefill:
            lib.ecq_set_fast_prefill(self.h, 1)
        if mtp and lib.ecq_load_mtp(self.h, str(mtp).encode()) < 0:
            raise RuntimeError(lib.ecq_last_error().decode())
        self.tmp = Path(tempfile.mkdtemp(prefix="ecq_real_")) / "out.json"

    def score(self, ids: list[int]) -> dict:
        if self.lib.ecq_score_ids(self.h, " ".join(map(str, ids)).encode(), str(self.tmp).encode()) < 0:
            raise RuntimeError(self.lib.ecq_last_error().decode())
        return json.loads(self.tmp.read_text())

    def generate(self, prompt: str, max_new: int) -> dict:
        if self.lib.ecq_generate(self.h, prompt.encode(), max_new, 1, 0, str(self.tmp).encode()) < 0:
            raise RuntimeError(self.lib.ecq_last_error().decode())
        d = json.loads(self.tmp.read_text())
        d.pop("steps", None)
        return d


# ----------------------------------------------------------------------------------------------- scoring


def score_mc(run: Runner, tok, it: dict) -> dict:
    p = tok.encode(chat(it["prompt"]), add_special_tokens=False).ids
    g = tok.encode(it["gold"], add_special_tokens=False).ids
    assert len(g) == 1, it["gold"]
    d = run.score(p + g)
    lp = d["logprob_next"]
    top = d["top10"][len(p) - 1]
    letter_ids = {tok.encode(x, add_special_tokens=False).ids[0]: x for x in LETTERS[:it["n_options"]]}
    first = top[0][0]
    best_letter = next((letter_ids[t] for t, _ in top if t in letter_ids), None)
    return {"id": it["id"], "group": it["group"], "gold": it["gold"], "first_token": first, "answer": letter_ids.get(first),
            "best_letter_in_top10": best_letter, "correct": letter_ids.get(first) == it["gold"],
            "gold_logprob": lp[-1], "prompt_nll": -math.fsum(lp[:-1]), "prompt_tokens": len(p) - 1}


def teacher_nll(run: Runner, tok, prefix: str, target: str) -> tuple[float, int]:
    a = tok.encode(prefix, add_special_tokens=False).ids
    b = tok.encode(prefix + target, add_special_tokens=False).ids
    k = next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), len(a))  # BPE may merge across the boundary
    d = run.score(b)
    lp = d["logprob_next"][k - 1:]
    return -math.fsum(lp), len(lp)


def last_number(text: str) -> str | None:
    m = re.search(r"answer is\s*\$?\s*(-?[\d,]*\.?\d+)", text, re.I)
    nums = [m.group(1)] if m else re.findall(r"-?[\d,]*\.?\d+", text)
    if not nums:
        return None
    x = nums[-1].replace(",", "").rstrip(".")
    try:
        f = float(x)
        return str(int(f)) if f == int(f) else str(f)
    except ValueError:
        return None


def score_gsm8k(run: Runner, tok, it: dict, max_new: int = 512) -> dict:
    g = run.generate(it["prompt"], max_new)
    ans = last_number(g["text"])
    nll, n = teacher_nll(run, tok, chat(it["prompt"]), it["reference"] + "<|im_end|>")
    return {"id": it["id"], "group": it["group"], "gold": it["gold"], "answer": ans, "correct": ans == it["gold"],
            "new_tokens": g["new_tokens"], "truncated": g["new_tokens"] >= max_new and g["output_ids"][-1] not in EOS,
            "decode_tok_per_s": g["decode_tok_per_s"], "first_token_seconds": g["first_token_seconds"],
            "spec_drafts": g.get("spec_drafts", 0), "spec_accepted": g.get("spec_accepted", 0),
            "ref_nll": nll, "ref_tokens": n, "output_ids": g["output_ids"], "text": g["text"]}


SANDBOX = "(version 1)(allow default)(deny network*)"


def run_tests(code: str, test: str, entry: str, timeout: float = 15.0) -> tuple[bool, str]:
    with tempfile.TemporaryDirectory(prefix="ecq_he_") as d:
        f = Path(d) / "t.py"
        f.write_text(code + "\n\n" + test + f"\n\ncheck({entry})\n", encoding="utf-8")
        cmd = ["python3", "-I", str(f)]
        if Path("/usr/bin/sandbox-exec").exists():
            cmd = ["/usr/bin/sandbox-exec", "-p", SANDBOX] + cmd
        try:
            r = subprocess.run(cmd, cwd=d, capture_output=True, text=True, timeout=timeout, env={"PATH": "/usr/bin:/bin"})
            return r.returncode == 0, r.stderr[-300:]
        except subprocess.TimeoutExpired:
            return False, "timeout"


def extract_code(text: str, it: dict) -> str:
    blocks = re.findall(r"```(?:python)?\n(.*?)```", text, re.S)
    code = max(blocks, key=len) if blocks else text
    if f"def {it['entry_point']}" not in code:
        code = it["code_prompt"] + code
    head = "\n".join(ln for ln in it["code_prompt"].splitlines() if ln.startswith(("import ", "from ")))
    return head + "\n" + code


def score_humaneval(run: Runner, tok, it: dict, max_new: int = 1024) -> dict:
    g = run.generate(it["prompt"], max_new)
    ok, err = run_tests(extract_code(g["text"], it), it["test"], it["entry_point"])
    nll, n = teacher_nll(run, tok, it["code_prompt"], it["canonical"])
    return {"id": it["id"], "group": it["group"], "correct": ok, "error": None if ok else err,
            "new_tokens": g["new_tokens"], "truncated": g["new_tokens"] >= max_new and g["output_ids"][-1] not in EOS,
            "decode_tok_per_s": g["decode_tok_per_s"], "first_token_seconds": g["first_token_seconds"],
            "spec_drafts": g.get("spec_drafts", 0), "spec_accepted": g.get("spec_accepted", 0),
            "ref_nll": nll, "ref_tokens": n, "output_ids": g["output_ids"], "text": g["text"]}


def score_longctx(run: Runner, tok, it: dict) -> dict:
    g = run.generate(it["prompt"], 16)
    return {"id": it["id"], "group": it["group"], "gold": it["gold"], "correct": it["gold"] in g["text"],
            "answer": g["text"].strip()[:40], "prompt_tokens": g["prompt_tokens"],
            "first_token_seconds": g["first_token_seconds"], "prefill_tok_per_s": g["prompt_tokens"] / g["first_token_seconds"]}


SCORERS = {"mmlu_pro": score_mc, "global_mmlu": score_mc, "gsm8k": score_gsm8k, "humaneval": score_humaneval, "longctx": score_longctx}


# ----------------------------------------------------------------------------------------------- summary


def boot_ci(x: list[float], reps: int = 4000) -> tuple[float, float]:
    rng = random.Random(SEED)
    st = sorted(sum(x[rng.randrange(len(x))] for _ in x) / len(x) for _ in range(reps))
    return st[int(0.025 * reps)], st[int(0.975 * reps) - 1]


def summarize(suite: str, rows: list[dict]) -> dict:
    acc = [float(r["correct"]) for r in rows]
    s = {"suite": suite, "items": len(rows), "accuracy": sum(acc) / len(acc), "accuracy_ci95": boot_ci(acc)}
    groups = sorted({r["group"] for r in rows})
    if len(groups) > 1:
        s["accuracy_by_group"] = {g: sum(r["correct"] for r in rows if r["group"] == g) / sum(1 for r in rows if r["group"] == g) for g in groups}
    if "gold_logprob" in rows[0]:
        s["mean_gold_logprob"] = sum(r["gold_logprob"] for r in rows) / len(rows)
        s["answered_with_a_letter"] = sum(r["answer"] is not None for r in rows) / len(rows)
        s["prompt_nll_per_token"] = math.fsum(r["prompt_nll"] for r in rows) / sum(r["prompt_tokens"] for r in rows)
    if "ref_nll" in rows[0]:
        s["reference_nll_per_token"] = math.fsum(r["ref_nll"] for r in rows) / sum(r["ref_tokens"] for r in rows)
        s["truncated"] = sum(r["truncated"] for r in rows) / len(rows)
        s["median_decode_tok_per_s"] = float(np.median([r["decode_tok_per_s"] for r in rows]))
        dr = sum(r["spec_drafts"] for r in rows)
        s["draft_acceptance"] = sum(r["spec_accepted"] for r in rows) / dr if dr else None
        s["median_new_tokens"] = float(np.median([r["new_tokens"] for r in rows]))
    if suite == "longctx":
        s["by_length"] = {g: {"retrieved": sum(r["correct"] for r in rows if r["group"] == g),
                              "of": sum(1 for r in rows if r["group"] == g),
                              "median_prefill_tok_per_s": float(np.median([r["prefill_tok_per_s"] for r in rows if r["group"] == g])),
                              "median_first_token_seconds": float(np.median([r["first_token_seconds"] for r in rows if r["group"] == g]))} for g in groups}
    return s


def cmd_run(a) -> int:
    out_dir = a.out or OUT_ROOT / a.model.stem
    prog = out_dir / f"{a.suite}.progress.jsonl"
    items = ITEMS[a.suite]()
    if a.limit:
        items = items[:: max(1, len(items) // a.limit)][: a.limit]
    done = {}
    if prog.exists():
        for ln in prog.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                r = json.loads(ln)
                done[r["id"]] = r
    tokdir = a.tokenizer_dir.resolve() if a.tokenizer_dir else TOKDIR
    run = Runner(a.model, a.mtp, 20480 if a.suite == "longctx" else 4096, a.fast_prefill, tokdir=tokdir)
    tok = tokenizer(tokdir)
    t0 = time.perf_counter()
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(prog, "a", encoding="utf-8") as pf:
        for i, it in enumerate(items):
            if it["id"] in done:
                continue
            r = SCORERS[a.suite](run, tok, it)
            done[it["id"]] = r
            pf.write(json.dumps(r, ensure_ascii=False) + "\n")
            pf.flush()
            if i % 25 == 0 or i == len(items) - 1:
                n = len(done)
                print(f"  {a.suite} {i + 1}/{len(items)}  accuracy so far {sum(x['correct'] for x in done.values()) / n:.3f}  {time.perf_counter() - t0:.0f} s", flush=True)
    rows = [done[it["id"]] for it in items]
    res = {"model": str(a.model.relative_to(ROOT)) if a.model.is_relative_to(ROOT) else a.model.name,
           "mtp_head": a.mtp.name if a.mtp else None, "fast_prefill": a.fast_prefill, "dataset": REVISIONS.get(a.suite), "seed": SEED,
           "limit": a.limit, "seconds": time.perf_counter() - t0, "summary": summarize(a.suite, rows), "rows": rows}
    save(out_dir / (f"{a.suite}.json" if not a.limit else f"{a.suite}.limit{a.limit}.json"), res)
    print(json.dumps(res["summary"], indent=1, ensure_ascii=False))
    return 0


def cmd_check(a) -> int:
    """In-process reuse with the MTP head: the same prompts twice in one process must give the same ids, and the same
    ids as a fresh-process plain run of the CLI."""
    run = Runner(a.model, a.mtp, 4096)
    prompts = [it["prompt"] for it in items_gsm8k()[:2]] + [items_humaneval()[0]["prompt"]]
    first = [run.generate(p, 96)["output_ids"] for p in prompts]
    second = [run.generate(p, 96)["output_ids"] for p in reversed(prompts)][::-1]
    fresh = []
    for p in prompts:
        j = Path(tempfile.mkdtemp(prefix="ecq_chk_")) / "o.json"
        subprocess.run([str(ROOT / "native/build/ectoquant"), "run", "--model", str(a.model), "--tokenizer-dir", str(TOKDIR),
                        "--prompt", p, "--max-tokens", "96", "--json", str(j)], check=True, capture_output=True)
        fresh.append(json.loads(j.read_text())["output_ids"])
    ok = first == second == fresh
    print({"same_twice_in_process": first == second, "same_as_fresh_plain_cli": first == fresh, "ok": ok})
    return 0 if ok else 1


def paired_nll_ratio(b: list[dict], o: list[dict], nll: str, n: str) -> dict:
    d = [(y[nll] - x[nll], x[n]) for x, y in zip(b, o)]
    point = math.exp(math.fsum(v for v, _ in d) / sum(k for _, k in d))
    rng = random.Random(SEED)
    st = sorted(math.exp(math.fsum(v for v, _ in s) / sum(k for _, k in s)) for s in ([d[rng.randrange(len(d))] for _ in d] for _ in range(4000)))
    return {"ratio": point, "ci95": [st[100], st[3899]]}


def cmd_compare(a) -> int:
    res = {"base": str(a.base), "other": str(a.other), "suites": {}}
    for f in sorted(Path(a.base).glob("*.json")):
        g = Path(a.other) / f.name
        if not g.exists() or "limit" in f.name:
            continue
        B, O = json.loads(f.read_text())["rows"], json.loads(g.read_text())["rows"]
        assert [r["id"] for r in B] == [r["id"] for r in O], f.name
        diff = [float(o["correct"]) - float(b["correct"]) for b, o in zip(B, O)]
        s = {"accuracy_base": sum(r["correct"] for r in B) / len(B), "accuracy_other": sum(r["correct"] for r in O) / len(O),
             "accuracy_diff_ci95": boot_ci(diff), "gained": sum(d > 0 for d in diff), "lost": sum(d < 0 for d in diff)}
        if "gold_logprob" in B[0]:
            s["gold_logprob_mean_diff"] = sum(o["gold_logprob"] - b["gold_logprob"] for b, o in zip(B, O)) / len(B)
            s["prompt_text_nll"] = paired_nll_ratio(B, O, "prompt_nll", "prompt_tokens")
            if f.stem == "global_mmlu":
                s["prompt_text_nll_by_language"] = {L: paired_nll_ratio([b for b in B if b["group"] == L], [o for o, b in zip(O, B) if b["group"] == L], "prompt_nll", "prompt_tokens") for L in LANGS}
        if "ref_nll" in B[0]:
            s["reference_nll"] = paired_nll_ratio(B, O, "ref_nll", "ref_tokens")
            s["identical_outputs"] = sum(b["output_ids"] == o["output_ids"] for b, o in zip(B, O))
        res["suites"][f.stem] = s
    save(Path(a.other) / "compare_vs_base.json", res)
    print(json.dumps(res, indent=1))
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=("run", "check", "compare"))
    ap.add_argument("--suite", choices=tuple(ITEMS))
    ap.add_argument("--model", type=Path)
    ap.add_argument("--tokenizer-dir", type=Path, help="override tokenizer directory (e.g. for Qwen3.5-9B)")
    ap.add_argument("--mtp", type=Path)
    ap.add_argument("--out", type=Path, help="result directory (default reports/real_tasks/<model stem>)")
    ap.add_argument("--fast-prefill", action="store_true", help="opt-in half-precision prefill (not bit-identical)")
    ap.add_argument("--limit", type=int, help="smoke test on this many evenly spaced items")
    ap.add_argument("--base", type=Path)
    ap.add_argument("--other", type=Path)
    a = ap.parse_args()
    if a.model:
        a.model = a.model.resolve()
    return {"run": cmd_run, "check": cmd_check, "compare": cmd_compare}[a.cmd](a)


if __name__ == "__main__":
    raise SystemExit(main())
