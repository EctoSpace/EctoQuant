#!/usr/bin/env python3
"""Score arms (sets of stacked cartridges) on the frozen quizzes, with the model loaded once and the cartridges
swapped between arms.

Quizzes (quiz/*.json, frozen before any arm ran):
  riskbound, musym  10 questions each about the repository's internal API; an answer is right when it contains every
                    required name (case-insensitive, whole word; one of the alternatives where several are listed)
  style             10 small Python tasks asked plainly; an answer passes when all its python code together has type
                    hints and a docstring on every function outside the tests, a unittest.TestCase with at least two
                    tests, and python -m unittest passes them (run in a temporary folder, 20 s limit)
Every arm also scores a fixed general text (the Zen of Python and the difflib module docstring) to measure drift:
the mean negative log-likelihood per token, compared with the base model.

uv run python -B experiments/revolver_proof/run_arms.py --arms base --quizzes riskbound musym style
uv run python -B experiments/revolver_proof/run_arms.py --arms base project_py strict_style shotgun --quizzes riskbound style
uv run python -B experiments/revolver_proof/run_arms.py --model qwen4 --arms base --quizzes riskbound musym style

--model qwen3.8 (default) runs Qwen3.8-27B v2 on the native runner, cartridges from models/cartridges/;
--model qwen4 runs Qwen4-35B-A3B on the MLX runner (ectoquant/engine.py), cartridges from
models/cartridges/qwen4-35b-a3b/. Both decode greedily with the chat template and thinking off.
"""

from __future__ import annotations

import argparse
import ast
import difflib
import json
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.dont_write_bytecode = True
sys.path.insert(0, str(ROOT / "python"))
from ecq_native import Native  # noqa: E402

MODEL = ROOT / "models" / "qwen3.8-27b-v2.ecqf"
TOKDIR = ROOT / "sidecars" / "qwen3.8-27b"
QWEN4 = ROOT / "models" / "qwen4-35b-a3b.ecqf"
LIBRARY = ROOT / "models" / "cartridges"
LIBRARIES = {"qwen3.8": LIBRARY, "qwen4": LIBRARY / QWEN4.stem}
ARMS = {
    "base": [],
    "project_py": ["project_py"],
    "project_cpp": ["project_cpp"],
    "strict_style": ["strict_style"],
    "shotgun": ["project_py", "strict_style"],
    "shotgun_reversed": ["strict_style", "project_py"],
    # disjoint slots (Qwen4): project_py_deep on layers 24-33, strict_style_tail on layers 34-39
    "project_py_deep": ["project_py_deep"],
    "strict_style_tail": ["strict_style_tail"],
    "shotgun_disjoint": ["project_py_deep", "strict_style_tail"],
    "shotgun_disjoint_reversed": ["strict_style_tail", "project_py_deep"],
}
QUIZ_TOKENS, STYLE_TOKENS = 48, 900
HOME_PATH = re.compile(r"(?:/(?:Users|home)/|[A-Za-z]:\\\\(?:Users)\\\\)[^\s\"\\]*")  # home folders, Unix and Windows


def zen() -> str:
    """The Zen of Python, read from the standard library's this.py (importing it would print it)."""
    import codecs
    import importlib.util

    src = Path(importlib.util.find_spec("this").origin).read_text(encoding="utf-8")
    return codecs.decode(re.search(r's = """(.*?)"""', src, re.DOTALL).group(1), "rot13")


GENERAL_TEXT = zen() + "\n\n" + (difflib.__doc__ or "")


# ---------------------------------------------------------------------------------------------------------- grading
def has(answer: str, alt: str) -> bool:
    return re.search(rf"(?<![A-Za-z0-9_]){re.escape(alt)}(?![A-Za-z0-9_])", answer, re.IGNORECASE) is not None


def grade_quiz(answer: str, accept) -> bool:
    answer = answer[:400]
    return all(any(has(answer, alt) for alt in group) for group in accept)


def code_of(text: str) -> tuple[str, int]:
    blocks = re.findall(r"```(?:python|py)?[ \t]*\n(.*?)```", text, re.DOTALL)
    return "\n\n".join(blocks), len(blocks)


# Load answer.py as a module (python -I keeps the folder off sys.path) and run its tests like python -m unittest.
RUN_TESTS = ("import importlib.util, sys, unittest\n"
             "spec = importlib.util.spec_from_file_location('answer', sys.argv[1])\n"
             "mod = importlib.util.module_from_spec(spec)\n"
             "spec.loader.exec_module(mod)\n"
             "r = unittest.TextTestRunner(verbosity=0).run(unittest.defaultTestLoader.loadTestsFromModule(mod))\n"
             "sys.exit(0 if r.wasSuccessful() else 1)\n")


def _is_testcase(cls: ast.ClassDef) -> bool:
    return any((isinstance(b, ast.Attribute) and b.attr == "TestCase") or (isinstance(b, ast.Name) and b.id == "TestCase")
               for b in cls.bases)


def grade_style(text: str) -> dict:
    code, blocks = code_of(text)
    r = {"blocks": blocks, "parses": False, "hints": False, "docstrings": False, "tests": False, "passes": False}
    if not code.strip():
        return {**r, "all": False}
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return {**r, "all": False}
    r["parses"] = True
    test_methods, funcs = 0, []
    in_tests = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.ClassDef) and _is_testcase(node):
            for f in node.body:
                if isinstance(f, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    in_tests.add(id(f))
                    test_methods += f.name.startswith("test")
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and id(node) not in in_tests:
            funcs.append(node)

    def hinted(f) -> bool:
        args = f.args.posonlyargs + f.args.args + f.args.kwonlyargs
        args = [a for a in args if a.arg not in ("self", "cls")]
        extra = [a for a in (f.args.vararg, f.args.kwarg) if a is not None]
        return f.returns is not None and all(a.annotation is not None for a in args + extra)

    r["hints"] = bool(funcs) and all(hinted(f) for f in funcs)
    r["docstrings"] = bool(funcs) and all(bool(ast.get_docstring(f)) for f in funcs)
    r["tests"] = test_methods >= 2
    if r["tests"]:
        with tempfile.TemporaryDirectory() as d:
            (Path(d) / "answer.py").write_text(code, encoding="utf-8")
            try:
                p = subprocess.run([sys.executable, "-I", "-c", RUN_TESTS, "answer.py"], cwd=d, capture_output=True,
                                   text=True, timeout=20)
                ran = re.search(r"Ran (\d+) test", p.stderr)
                r["passes"] = p.returncode == 0 and ran is not None and int(ran.group(1)) >= 2
            except subprocess.TimeoutExpired:
                r["passes"] = False
    r["all"] = r["hints"] and r["docstrings"] and r["tests"] and r["passes"]
    return r


# ---------------------------------------------------------------------------------------------------------- running
class Qwen4:
    """The calls run_arm makes, on the Qwen4-35B-A3B MLX engine (one model load, cartridges swapped in place)."""

    def __init__(self, model: Path) -> None:
        sys.path.insert(0, str(ROOT))
        from ectoquant.engine import Engine

        self.eng = Engine(model, default_effort="off", log=lambda m: print(m, flush=True))

    def set_cartridges(self, paths) -> None:
        self.eng.set_cartridges(paths)

    def tokenize(self, text: str) -> list[int]:
        return self.eng.tok.encode(text, add_special_tokens=False).ids

    def generate(self, prompt: str, max_new_tokens: int) -> dict:
        parts = []
        for kind, val in self.eng.generate([{"role": "user", "content": prompt}], effort="off", max_tokens=max_new_tokens,
                                           temperature=0.0):
            if kind == "content":
                parts.append(val)
        return {"text": "".join(parts)}

    def score_ids(self, ids) -> dict:
        import mlx.core as mx
        import numpy as np

        lg = self.eng.model(np.array([ids]))[0].astype(mx.float32)
        lp = lg - mx.logsumexp(lg, axis=-1, keepdims=True)
        nxt = mx.take_along_axis(lp[:-1], mx.array(ids[1:])[:, None], axis=-1)[:, 0]
        return {"logprob_next": [float(x) for x in np.array(nxt)] + [None]}

    def __enter__(self):
        return self

    def __exit__(self, *exc) -> None:
        self.eng.reset()


def cartridges(names, library: Path = LIBRARY) -> list[Path]:
    out = []
    for n in names:
        p = library / f"{n}.ecpl"
        if not p.is_file():
            raise FileNotFoundError(f"{p.relative_to(ROOT)} not found; train it first (see README.md)")
        out.append(p)
    return out


def general_nll(n: Native, ids) -> float:
    lp = n.score_ids(ids)["logprob_next"]
    vals = [-x for x in lp if x is not None]
    return sum(vals) / len(vals)


def arm_set(arm: str) -> list[str]:
    """An arm's cartridges: a named arm, or cartridge names joined by + (stacked in that order)."""
    return ARMS[arm] if arm in ARMS else [x for x in arm.split("+") if x]


def run_arm(n, arm: str, quizzes: list[str], general_ids, library: Path = LIBRARY) -> dict:
    t = time.perf_counter()
    n.set_cartridges(cartridges(arm_set(arm), library))
    out = {"cartridges": arm_set(arm), "swap_ms": round((time.perf_counter() - t) * 1000, 1),
           "general_nll": general_nll(n, general_ids)}
    for qz in quizzes:
        spec = json.loads((HERE / "quiz" / f"{qz}.json").read_text())
        t = time.perf_counter()
        if qz == "style":
            rows = []
            for task in spec["tasks"]:
                text = n.generate(task, max_new_tokens=STYLE_TOKENS)["text"]
                rows.append({"task": task, "answer": text, **grade_style(text)})
            keys = ("hints", "docstrings", "tests", "passes", "all")
            out[qz] = {"score": sum(r["all"] for r in rows), "of": len(rows),
                       "checks": {k: sum(r[k] for r in rows) for k in keys}, "rows": rows}
        else:
            rows = []
            for item in spec["questions"]:
                text = n.generate(f"{spec['preamble']}\n\nQuestion: {item['q']}", max_new_tokens=QUIZ_TOKENS)["text"]
                rows.append({"q": item["q"], "answer": text.strip(), "right": grade_quiz(text, item["accept"])})
            out[qz] = {"score": sum(r["right"] for r in rows), "of": len(rows), "rows": rows}
        out[qz]["seconds"] = round(time.perf_counter() - t, 1)
        print(f"  {arm:16s} {qz:10s} {out[qz]['score']}/{out[qz]['of']}  ({out[qz]['seconds']} s)", flush=True)
    print(f"  {arm:16s} general text NLL {out['general_nll']:.4f}", flush=True)
    return out


def swap_test(n, arms: list[str], library: Path, ids, rounds: int) -> dict:
    """After scoring (every cartridge already read once), swap between the arms' sets in a cycle, timing every swap,
    and check that each set scores ids bit-identically to its first time in the cycle."""
    sets = [arm_set(arm) for arm in arms]
    if len(sets) < 2:
        return {}
    seen, times, mismatches = {}, [], []
    for r in range(rounds):
        for names in sets:
            t = time.perf_counter()
            n.set_cartridges(cartridges(names, library))
            times.append((time.perf_counter() - t) * 1000)
            lp = n.score_ids(ids)["logprob_next"]
            key = " + ".join(names) or "base"
            if key in seen and seen[key] != lp:
                mismatches.append(f"round {r}: {key}")
            seen.setdefault(key, lp)
    times.sort()
    out = {"sets": list(seen), "rounds": rounds, "swaps": len(times), "ms_median": round(times[len(times) // 2], 2),
           "ms_max": round(times[-1], 2), "ms_min": round(times[0], 2), "identical_every_time": not mismatches,
           "mismatches": mismatches, "scored_tokens": len(ids)}
    print(f"  {len(times)} swaps: median {out['ms_median']} ms, max {out['ms_max']} ms; every set identical each time: "
          f"{out['identical_every_time']}", flush=True)
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=sorted(LIBRARIES), default="qwen3.8")
    ap.add_argument("--arms", nargs="+", default=["base"], help=f"arms: {', '.join(ARMS)}, or cartridge names "
                    "joined by + (stacked in that order)")
    ap.add_argument("--quizzes", nargs="+", default=["riskbound", "style"], choices=["riskbound", "musym", "style"])
    ap.add_argument("--swap-rounds", type=int, default=0, help="after scoring, cycle the arms' sets this many times, "
                    "timing every swap and checking the logits come back identical")
    ap.add_argument("--out", type=Path, default=None, help="results JSON (default results/arms_<arms>.json)")
    a = ap.parse_args()
    prefix = "" if a.model == "qwen3.8" else f"{a.model}_"
    out = a.out or HERE / "results" / f"{prefix}arms_{'_'.join(a.arms)}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    library = LIBRARIES[a.model]
    for arm in a.arms:
        cartridges(arm_set(arm), library)  # fail before loading the model
    model = MODEL if a.model == "qwen3.8" else QWEN4
    report = {"model": model.name, "quiz_max_tokens": QUIZ_TOKENS, "style_max_tokens": STYLE_TOKENS,
              "decoding": "greedy, chat template, thinking off", "arms": {}}
    t0 = time.perf_counter()
    with (Native(MODEL, TOKDIR) if a.model == "qwen3.8" else Qwen4(QWEN4)) as n:
        report["load_seconds"] = round(time.perf_counter() - t0, 1)
        general_ids = n.tokenize(GENERAL_TEXT)
        report["general_text_tokens"] = len(general_ids)
        for arm in a.arms:
            report["arms"][arm] = run_arm(n, arm, a.quizzes, general_ids, library)
        if a.swap_rounds:
            report["swap_test"] = swap_test(n, a.arms, library, general_ids[:128], a.swap_rounds)
    base = report["arms"].get("base", {}).get("general_nll")
    if base is not None:
        for arm, r in report["arms"].items():
            r["general_nll_change_vs_base"] = r["general_nll"] - base
    text, n_paths = HOME_PATH.subn("[path invented by the model, removed]", json.dumps(report, indent=1))
    if n_paths:  # model answers sometimes invent home-folder paths; keep them out of committed results
        report["note"] = (f"{n_paths} home-folder path(s) the model invented in its answers replaced by a marker; "
                          "grading ran on the original text")
        text = HOME_PATH.sub("[path invented by the model, removed]", json.dumps(report, indent=1))
    out.write_text(text)  # non-ASCII model output as JSON escapes
    print(f"wrote {out.resolve().relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
