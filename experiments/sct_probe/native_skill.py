#!/usr/bin/env python3
"""Part 2 native-runner steps (the compiled C/Metal `ectoquant` CLI; never run while an MLX job is running).

  python3 -B experiments/sct_probe/native_skill.py teacher            # self-distilled targets for the 30 train prompts
  python3 -B experiments/sct_probe/native_skill.py eval --tag off     # OFF = identity.ecpl, ON = --ecpl models/sct_skill_test.ecpl
  python3 -B experiments/sct_probe/native_skill.py eval --tag on --ecpl models/sct_skill_test.ecpl
  python3 -B experiments/sct_probe/native_skill.py ppl --tag on --ecpl models/sct_skill_test.ecpl [--fast-prefill]
  python3 -B experiments/sct_probe/native_skill.py speed --tag on --ecpl models/sct_skill_test.ecpl

Teacher targets: the base model (cartridge OFF) answers each train prompt with the format instruction prepended; only
outputs that pass the strict checker are kept. Training then sees only the plain prompt (context distillation).
All token ids come from the native tokenizer (`ectoquant tokenize`, chat template, thinking off) so training and
evaluation use the same ids.
"""

from __future__ import annotations

import argparse
import json
import math
import subprocess
import time
from pathlib import Path

import common as C

SK = C.WORK / "skill"
PROMPTS = json.loads((C.HERE / "skill_prompts.json").read_text(encoding="utf-8"))


def native(args: list[str]) -> subprocess.CompletedProcess:
    r = subprocess.run([C.rel(C.NATIVE)] + args, cwd=C.ROOT, capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(C.sanitize(r.stderr[-3000:]))
    return r


def base_args(ecpl: Path) -> list[str]:
    return ["--model", C.rel(C.MODEL), "--tokenizer-dir", C.rel(C.TOKDIR), "--ecpl", C.rel(ecpl)]


def tokenize_chat(text: str, stem: str) -> list[int]:
    pf, out = SK / f"{stem}.prompt.txt", SK / f"{stem}.ids.txt"
    pf.write_text(text, encoding="utf-8")
    native(["tokenize", "--model", C.rel(C.MODEL), "--tokenizer-dir", C.rel(C.TOKDIR), "--prompt-file", C.rel(pf), "--out", C.rel(out)])
    return [int(t) for t in out.read_text().replace(",", " ").split()]


def generate(ids: list[int], ecpl: Path, stem: str, max_tokens: int, fast: bool = False) -> dict:
    idf, js = SK / f"{stem}.in.txt", SK / f"{stem}.out.json"
    idf.write_text(" ".join(map(str, ids)))
    native(["run"] + base_args(ecpl) + ["--ids-file", C.rel(idf), "--max-tokens", str(max_tokens), "--json", C.rel(js)]
           + (["--fast-prefill"] if fast else []))
    return json.loads(js.read_text(encoding="utf-8"))


def cmd_teacher(a) -> int:
    rows = []
    for i, p in enumerate(PROMPTS["train"]):
        plain = tokenize_chat(p, f"train{i:02d}_plain")
        instr = tokenize_chat(PROMPTS["teacher_instruction"] + p, f"train{i:02d}_teacher")
        g = generate(instr, C.IDENTITY, f"train{i:02d}_teacher", a.max_tokens)
        ok, why = C.strict_check(g["text"])
        ended = bool(g["output_ids"]) and g["output_ids"][-1] in (248046, 248044)
        rows.append({"i": i, "prompt": p, "plain_ids": plain, "target_ids": g["output_ids"], "text": g["text"],
                     "pass": ok and ended, "why": why if ok else why, "ended_with_eos": ended})
        print(f"train {i:2d} {'PASS' if ok and ended else 'FAIL'} {len(g['output_ids']):3d} tok  {g['text'][:90]!r}", flush=True)
    C.save_json(SK / "teacher.json", rows)
    print(f"teacher targets passing: {sum(r['pass'] for r in rows)}/{len(rows)}")
    return 0


def cmd_eval(a) -> int:
    ecpl = Path(a.ecpl) if a.ecpl else C.IDENTITY
    rows = []
    for split in ("test", "train") if a.with_train else ("test",):
        for i, p in enumerate(PROMPTS[split]):
            ids = tokenize_chat(p, f"{split}{i:02d}_plain")
            g = generate(ids, ecpl, f"{split}{i:02d}_{a.tag}", a.max_tokens, a.fast_prefill)
            ok, why = C.strict_check(g["text"])
            rows.append({"split": split, "i": i, "prompt": p, "pass": ok, "why": why, "text": g["text"],
                         "new_tokens": g["new_tokens"], "decode_tok_per_s": g["decode_tok_per_s"]})
            print(f"{a.tag} {split} {i:2d} {'PASS' if ok else 'FAIL'} {g['new_tokens']:3d} tok  {why:40s} {g['text'][:80]!r}", flush=True)
    summ = {s: f"{sum(r['pass'] for r in rows if r['split'] == s)}/{sum(1 for r in rows if r['split'] == s)}" for s in {r['split'] for r in rows}}
    C.save_json(SK / f"eval_{a.tag}.json", {"ecpl": C.rel(ecpl), "fast_prefill": a.fast_prefill, "pass": summ, "rows": rows})
    print("pass", summ)
    return 0


def cmd_ppl(a) -> int:
    ecpl = Path(a.ecpl) if a.ecpl else C.IDENTITY
    nll, n = 0.0, 0
    for wi, wf in enumerate(C.PPL_WINDOWS):
        js = SK / f"ppl_{a.tag}{'_fast' if a.fast_prefill else ''}_win{wi}.json"
        native(["score"] + base_args(ecpl) + ["--ids-file", C.rel(wf), "--json", C.rel(js)] + (["--fast-prefill"] if a.fast_prefill else []))
        lp = json.loads(js.read_text())["logprob_next"]
        nll -= sum(lp)
        n += len(lp)
    rec = {"ecpl": C.rel(ecpl), "fast_prefill": a.fast_prefill, "n_pred": n, "nll_sum": nll, "ppl": math.exp(nll / n)}
    C.save_json(SK / f"ppl_{a.tag}{'_fast' if a.fast_prefill else ''}.json", rec)
    print(json.dumps(rec))
    return 0


def cmd_speed(a) -> int:
    """Fixed-length decode: 64 WikiText ids in, 128 tokens out (raw continuation, so EOS does not cut it short)."""
    ecpl = Path(a.ecpl) if a.ecpl else C.IDENTITY
    ids = [int(t) for t in C.PPL_WINDOWS[1].read_text().split()][:64]
    out = []
    for fast in (False, True):
        for rep in range(a.repeats):
            g = generate(ids, ecpl, f"speed_{a.tag}_{'fast' if fast else 'exact'}_{rep}", 128, fast)
            out.append({"fast_prefill": fast, "rep": rep, "new_tokens": g["new_tokens"], "decode_tok_per_s": g["decode_tok_per_s"],
                        "first_token_seconds": g["first_token_seconds"], "output_ids": g["output_ids"]})
            print(f"{a.tag} fast={fast} rep {rep}: {g['new_tokens']} tok, decode {g['decode_tok_per_s']:.2f} tok/s, "
                  f"first token {g['first_token_seconds']:.3f} s", flush=True)
    C.save_json(SK / f"speed_{a.tag}.json", {"ecpl": C.rel(ecpl), "runs": out})
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=("teacher", "eval", "ppl", "speed"))
    ap.add_argument("--tag", default="off")
    ap.add_argument("--ecpl")
    ap.add_argument("--fast-prefill", action="store_true")
    ap.add_argument("--with-train", action="store_true")
    ap.add_argument("--max-tokens", type=int, default=200)
    ap.add_argument("--repeats", type=int, default=3)
    a = ap.parse_args()
    SK.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    rc = {"teacher": cmd_teacher, "eval": cmd_eval, "ppl": cmd_ppl, "speed": cmd_speed}[a.cmd](a)
    print(f"{a.cmd} done in {time.time() - t0:.0f} s")
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
