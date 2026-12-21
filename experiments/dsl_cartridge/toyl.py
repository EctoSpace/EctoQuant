#!/usr/bin/env python3
"""Toyl: a small invented imperative language used only as a skill the base model cannot already know.

The task is translation: a random Python function (a closed subset: int arithmetic, if/else, for-range loops,
abs/min/max, boolean conditions) goes in, the equivalent Toyl function comes out. The translation is deterministic,
so every Python function has exactly one correct Toyl text. Scoring is (a) exact text match and (b) execution: the
Toyl output is parsed and run by the interpreter below on fixed inputs and must return what the Python returns.

Toyl in one example (Python on the left of the arrow, Toyl on the right):

    def tally(a, n):                    fn tally a n ::
        s = 0                             s <- 0
        for i in range(a, n):             walk i over a..n ->
            if i % 3 == 0:                  when [eq? [rem i 3] 0] ->
                s += i                        s <- [sum s i]
            else:                           otherwise ->
                s -= 1                        s <- [dif s 1]
        return s                            done
                                          done
                                          out s
                                        ;;

  python3 -B experiments/dsl_cartridge/toyl.py build      # writes work/data.json (train / dev / test / ood splits)
  python3 -B experiments/dsl_cartridge/toyl.py selftest   # generator, renderers and interpreter agree on every program
"""

from __future__ import annotations

import argparse
import ast
import json
import random
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
WORK = HERE / "work"

BIN = {"+": "sum", "-": "dif", "*": "mul", "//": "quo", "%": "rem"}
CMP = {"<": "lt?", ">": "gt?", "==": "eq?", "!=": "ne?", "<=": "le?", ">=": "ge?"}
CALL = {"abs": "mag", "min": "low", "max": "high"}
FN_NAMES = ("tally", "blend", "score", "mix", "fold_up", "spread", "weigh", "climb", "drift", "pack", "trim", "count_up",
            "merge", "shift", "probe", "stack_up", "grade", "pulse", "split_sum", "edge")
VARS = ("a", "b", "c", "n", "m", "x", "y", "total", "acc", "s", "t", "cnt", "val", "best", "lo", "hi")
LOOP_VARS = ("i", "j", "k")

PROMPT = "Translate this Python function to Toyl.\n\n```python\n{src}\n```"

SPEC = """Toyl is a small programming language. Translation rules from Python:
- `def f(a, b):` becomes `fn f a b ::` and the function ends with a line `;;`.
- Every block is indented by 2 spaces per level, starting at 2 spaces inside the function.
- Expressions are prefix forms in square brackets: `a + b` is `[sum a b]`, `a - b` is `[dif a b]`, `a * b` is `[mul a b]`,
  `a // b` is `[quo a b]`, `a % b` is `[rem a b]`, `abs(a)` is `[mag a]`, `min(a, b)` is `[low a b]`, `max(a, b)` is `[high a b]`.
- Comparisons: `<` is `lt?`, `>` is `gt?`, `==` is `eq?`, `!=` is `ne?`, `<=` is `le?`, `>=` is `ge?`, e.g. `x < 3` is `[lt? x 3]`.
- `p and q` is `[both p q]`, `p or q` is `[either p q]`, `not p` is `[nay p]`.
- `x = e` is `x <- E`. `x += e` is `x <- [sum x E]` (same for `-=` with dif and `*=` with mul).
- `if c:` ... `else:` ... is `when C ->` ... `otherwise ->` ... `done` (no `otherwise ->` part if there is no else).
- `for i in range(a, b):` is `walk i over a..b ->` ... `done`; `range(n)` is `0..n`.
- `return e` is `out E`.
Reply with only the Toyl code, no fences and no explanation."""


# =============================================================================================
# Random programs
# =============================================================================================


class Gen:
    """Random closed-subset Python functions. depth = nesting of if/for blocks; for_in_if controls whether a for loop
    may appear inside an if branch (held out of training to test composition)."""

    def __init__(self, rng: random.Random, n_stmts: tuple[int, int], max_depth: int, for_in_if: bool, must_for_in_if: bool = False):
        self.r = rng
        self.n_stmts, self.max_depth, self.for_in_if, self.must = n_stmts, max_depth, for_in_if, must_for_in_if

    def expr(self, scope: list[str], d: int = 0):
        r = self.r
        roll = r.random()
        if d >= 2 or roll < 0.35:
            return ("var", r.choice(scope)) if (scope and r.random() < 0.7) else ("num", r.randint(0, 9))
        if roll < 0.85:
            op = r.choice(("+", "-", "*", "+", "-", "//", "%"))
            if op in ("//", "%"):
                return ("bin", op, self.expr(scope, d + 1), ("num", r.randint(2, 9)))
            return ("bin", op, self.expr(scope, d + 1), self.expr(scope, d + 1))
        f = r.choice(("abs", "min", "max"))
        args = [self.expr(scope, d + 1)] if f == "abs" else [self.expr(scope, d + 1), self.expr(scope, d + 1)]
        return ("call", f, args)

    def cond(self, scope: list[str], d: int = 0):
        r = self.r
        roll = r.random()
        if d == 0 and roll < 0.12:
            return ("and" if r.random() < 0.5 else "or", self.cond(scope, 1), self.cond(scope, 1))
        if d == 0 and roll < 0.18:
            return ("not", self.cond(scope, 1))
        return ("cmp", r.choice(tuple(CMP)), self.expr(scope, 1), ("num", r.randint(0, 9)) if r.random() < 0.6 else self.expr(scope, 1))

    def block(self, scope: list[str], depth: int, n: int, in_if: bool, loops: list[str]) -> list:
        r = self.r
        out = []
        local = list(scope)
        for _ in range(n):
            roll = r.random()
            can_nest = depth < self.max_depth
            if can_nest and roll < 0.22:
                c = self.cond(local)
                body = self.block(local, depth + 1, r.randint(1, 2), True, loops)
                orelse = self.block(local, depth + 1, r.randint(1, 2), True, loops) if r.random() < 0.55 else None
                out.append(("if", c, body, orelse))
            elif can_nest and roll < 0.40 and (self.for_in_if or not in_if) and len(loops) < len(LOOP_VARS):
                lv = next(v for v in LOOP_VARS if v not in loops)
                stop = ("num", r.randint(2, 6)) if r.random() < 0.5 else ("bin", "%", ("var", r.choice(local)), ("num", r.randint(3, 7)))
                start = None if r.random() < 0.6 else ("num", r.randint(0, 2))
                body = self.block(local + [lv], depth + 1, r.randint(1, 2), in_if, loops + [lv])
                out.append(("for", lv, start, stop, body))
            elif roll < 0.62 and local:
                tgt = r.choice([v for v in local if v not in LOOP_VARS] or local[:1])
                if tgt in LOOP_VARS:
                    continue
                out.append(("aug", r.choice(("+", "+", "-", "*")), tgt, self.expr(local, 1)))
            else:
                if depth == 0 or r.random() < 0.5:
                    v = r.choice([v for v in VARS if v not in local] or VARS[:1])
                else:
                    v = r.choice([v for v in local if v not in LOOP_VARS] or [VARS[0]])
                out.append(("assign", v, self.expr(local)))
                if depth == 0 and v not in local:
                    local.append(v)
        return out

    def program(self) -> dict:
        r = self.r
        params = r.sample(VARS[:7], r.randint(1, 3))
        while True:
            body = self.block(params, 0, r.randint(*self.n_stmts), False, [])
            if not self.must or has_for_in_if(body):
                break
        defined = [p for p in params] + [s[1] for s in body if s[0] == "assign"]
        body.append(("return", ("bin", r.choice(("+", "-")), ("var", r.choice(defined)), ("var", r.choice(defined)))
                     if r.random() < 0.4 else ("var", r.choice(defined))))
        return {"name": r.choice(FN_NAMES), "params": params, "body": body}


def has_for_in_if(body: list, in_if: bool = False) -> bool:
    for s in body:
        if s[0] == "for" and (in_if or has_for_in_if(s[4], in_if)):
            return True
        if s[0] == "if" and (has_for_in_if(s[2], True) or (s[3] is not None and has_for_in_if(s[3], True))):
            return True
    return False


def depth_of(body: list) -> int:
    best = 0
    for s in body:
        if s[0] == "if":
            best = max(best, 1 + max(depth_of(s[2]), depth_of(s[3] or [])))
        elif s[0] == "for":
            best = max(best, 1 + depth_of(s[4]))
    return best


# =============================================================================================
# Renderers
# =============================================================================================


def py_expr(e) -> str:
    k = e[0]
    if k == "num":
        return str(e[1])
    if k == "var":
        return e[1]
    if k == "bin":
        return f"{py_sub(e[2])} {e[1]} {py_sub(e[3])}"
    if k == "call":
        return f"{e[1]}({', '.join(py_expr(a) for a in e[2])})"
    if k == "cmp":
        return f"{py_sub(e[2])} {e[1]} {py_sub(e[3])}"
    if k in ("and", "or"):
        return f"({py_expr(e[1])}) {k} ({py_expr(e[2])})"
    if k == "not":
        return f"not ({py_expr(e[1])})"
    raise ValueError(k)


def py_sub(e) -> str:
    return f"({py_expr(e)})" if e[0] in ("bin", "cmp") else py_expr(e)


def py_lines(body: list, ind: int) -> list[str]:
    p = "    " * ind
    out = []
    for s in body:
        k = s[0]
        if k == "assign":
            out.append(f"{p}{s[1]} = {py_expr(s[2])}")
        elif k == "aug":
            out.append(f"{p}{s[2]} {s[1]}= {py_expr(s[3])}")
        elif k == "if":
            out.append(f"{p}if {py_expr(s[1])}:")
            out += py_lines(s[2], ind + 1)
            if s[3] is not None:
                out.append(f"{p}else:")
                out += py_lines(s[3], ind + 1)
        elif k == "for":
            rng = py_expr(s[3]) if s[2] is None else f"{py_expr(s[2])}, {py_expr(s[3])}"
            out.append(f"{p}for {s[1]} in range({rng}):")
            out += py_lines(s[4], ind + 1)
        elif k == "return":
            out.append(f"{p}return {py_expr(s[1])}")
    return out


def to_python(prog: dict) -> str:
    return "\n".join([f"def {prog['name']}({', '.join(prog['params'])}):"] + py_lines(prog["body"], 1))


def ty_expr(e) -> str:
    k = e[0]
    if k == "num":
        return str(e[1])
    if k == "var":
        return e[1]
    if k == "bin":
        return f"[{BIN[e[1]]} {ty_expr(e[2])} {ty_expr(e[3])}]"
    if k == "call":
        return f"[{CALL[e[1]]} {' '.join(ty_expr(a) for a in e[2])}]"
    if k == "cmp":
        return f"[{CMP[e[1]]} {ty_expr(e[2])} {ty_expr(e[3])}]"
    if k in ("and", "or"):
        return f"[{'both' if k == 'and' else 'either'} {ty_expr(e[1])} {ty_expr(e[2])}]"
    if k == "not":
        return f"[nay {ty_expr(e[1])}]"
    raise ValueError(k)


def ty_lines(body: list, ind: int) -> list[str]:
    p = "  " * ind
    out = []
    for s in body:
        k = s[0]
        if k == "assign":
            out.append(f"{p}{s[1]} <- {ty_expr(s[2])}")
        elif k == "aug":
            out.append(f"{p}{s[2]} <- [{BIN[s[1]]} {s[2]} {ty_expr(s[3])}]")
        elif k == "if":
            out.append(f"{p}when {ty_expr(s[1])} ->")
            out += ty_lines(s[2], ind + 1)
            if s[3] is not None:
                out.append(f"{p}otherwise ->")
                out += ty_lines(s[3], ind + 1)
            out.append(f"{p}done")
        elif k == "for":
            start = "0" if s[2] is None else ty_expr(s[2])
            out.append(f"{p}walk {s[1]} over {start}..{ty_expr(s[3])} ->")
            out += ty_lines(s[4], ind + 1)
            out.append(f"{p}done")
        elif k == "return":
            out.append(f"{p}out {ty_expr(s[1])}")
    return out


def to_toyl(prog: dict) -> str:
    return "\n".join([f"fn {prog['name']} {' '.join(prog['params'])} ::"] + ty_lines(prog["body"], 1) + [";;"])


# =============================================================================================
# Toyl parser and interpreter (scores model output by execution)
# =============================================================================================


class ToylError(Exception):
    pass


OPS = {"sum": lambda a, b: a + b, "dif": lambda a, b: a - b, "mul": lambda a, b: a * b,
       "quo": lambda a, b: a // b, "rem": lambda a, b: a % b, "low": min, "high": max,
       "lt?": lambda a, b: int(a < b), "gt?": lambda a, b: int(a > b), "eq?": lambda a, b: int(a == b),
       "ne?": lambda a, b: int(a != b), "le?": lambda a, b: int(a <= b), "ge?": lambda a, b: int(a >= b),
       "both": lambda a, b: int(bool(a) and bool(b)), "either": lambda a, b: int(bool(a) or bool(b))}
UNARY = {"mag": abs, "nay": lambda a: int(not a)}


def parse_expr(src: str):
    toks = src.replace("[", " [ ").replace("]", " ] ").split()
    pos = 0

    def one():
        nonlocal pos
        if pos >= len(toks):
            raise ToylError("expression ends early")
        t = toks[pos]
        pos += 1
        if t == "[":
            if pos >= len(toks):
                raise ToylError("empty bracket")
            op = toks[pos]
            pos += 1
            args = []
            while pos < len(toks) and toks[pos] != "]":
                args.append(one())
            if pos >= len(toks):
                raise ToylError("missing ]")
            pos += 1
            if op in OPS and len(args) == 2 or op in UNARY and len(args) == 1:
                return (op, args)
            raise ToylError(f"bad form [{op} ...] with {len(args)} args")
        if t.isdigit():
            return ("num", int(t))
        if t.isidentifier():
            return ("var", t)
        raise ToylError(f"bad token {t!r}")

    e = one()
    if pos != len(toks):
        raise ToylError("trailing tokens in expression")
    return e


def parse_toyl(text: str) -> dict:
    lines = [ln.rstrip() for ln in text.replace("<|im_end|>", "").strip().splitlines() if ln.strip()]
    if not lines or not lines[0].startswith("fn ") or not lines[0].endswith(" ::") or lines[-1] != ";;":
        raise ToylError("bad function header or footer")
    head = lines[0][3:-3].split()
    if not head:
        raise ToylError("missing function name")
    pos = 1

    def block(ind: int) -> list:
        nonlocal pos
        out = []
        while pos < len(lines) - 1:
            ln = lines[pos]
            cur = len(ln) - len(ln.lstrip(" "))
            if cur < ind:
                return out
            if cur != ind:
                raise ToylError(f"bad indent on line {pos + 1}")
            s = ln.strip()
            if s in ("done", "otherwise ->"):
                return out
            pos += 1
            if s.startswith("when ") and s.endswith(" ->"):
                c = parse_expr(s[5:-3])
                body = block(ind + 2)
                orelse = None
                if pos < len(lines) - 1 and lines[pos] == " " * ind + "otherwise ->":
                    pos += 1
                    orelse = block(ind + 2)
                if pos >= len(lines) - 1 or lines[pos] != " " * ind + "done":
                    raise ToylError("when without done")
                pos += 1
                out.append(("if", c, body, orelse))
            elif s.startswith("walk ") and s.endswith(" ->"):
                parts = s[5:-3].split(" over ", 1)
                if len(parts) != 2 or ".." not in parts[1]:
                    raise ToylError("bad walk header")
                a, b = parts[1].split("..", 1)
                body = block(ind + 2)
                if pos >= len(lines) - 1 or lines[pos] != " " * ind + "done":
                    raise ToylError("walk without done")
                pos += 1
                out.append(("for", parts[0].strip(), parse_expr(a), parse_expr(b), body))
            elif s.startswith("out "):
                out.append(("return", parse_expr(s[4:])))
            elif " <- " in s:
                v, e = s.split(" <- ", 1)
                if not v.isidentifier():
                    raise ToylError(f"bad target {v!r}")
                out.append(("assign", v, parse_expr(e)))
            else:
                raise ToylError(f"unknown statement {s!r}")
        return out

    body = block(2)
    if pos != len(lines) - 1:
        raise ToylError(f"unparsed line {pos + 1}")
    return {"name": head[0], "params": head[1:], "body": body}


class _Return(Exception):
    def __init__(self, v):
        self.v = v


def run_toyl(prog: dict, args: list[int], budget: int = 200000) -> int:
    env = dict(zip(prog["params"], args))
    steps = [0]

    def ev(e):
        k = e[0]
        if k == "num":
            return e[1]
        if k == "var":
            if e[1] not in env:
                raise ToylError(f"undefined {e[1]}")
            return env[e[1]]
        vals = [ev(x) for x in e[1]]
        return (OPS[k] if k in OPS else UNARY[k])(*vals)

    def ex(body):
        for s in body:
            steps[0] += 1
            if steps[0] > budget:
                raise ToylError("step budget")
            if s[0] == "assign":
                env[s[1]] = ev(s[2])
            elif s[0] == "if":
                ex(s[2] if ev(s[1]) else (s[3] or []))
            elif s[0] == "for":
                for v in range(ev(s[2]), ev(s[3])):
                    env[s[1]] = v
                    ex(s[4])
            elif s[0] == "return":
                raise _Return(ev(s[1]))

    if len(args) != len(prog["params"]):
        raise ToylError("arity")
    try:
        ex(prog["body"])
    except _Return as r:
        return r.v
    except ZeroDivisionError as e:
        raise ToylError("division by zero") from e
    raise ToylError("no out")


def run_python(src: str, args: list[int]):
    tree = ast.parse(src)
    ns: dict = {}
    exec(compile(tree, "<toyl-src>", "exec"), {"__builtins__": {"range": range, "abs": abs, "min": min, "max": max}}, ns)
    return next(iter(ns.values()))(*args)


def score(output: str, row: dict) -> dict:
    """exact: stripped text equal to the reference. exec: parses and returns the reference value on every test input."""
    out = output.replace("<|im_end|>", "").strip()
    exact = out == row["toyl"].strip()
    try:
        prog = parse_toyl(out)
        ok = all(run_toyl(prog, a) == v for a, v in zip(row["inputs"], row["outputs"]))
        why = "ok" if ok else "wrong result"
    except ToylError as e:
        ok, why = False, f"error: {e}"
    except RecursionError:
        ok, why = False, "error: recursion"
    return {"exact": exact, "exec": ok, "why": why}


# =============================================================================================
# Dataset
# =============================================================================================

SPLITS = {  # name: (count, n_stmts, max_depth, for_in_if, must_for_in_if, seed)
    "train": (300, (2, 5), 2, False, False, 101),
    "dev": (40, (2, 5), 2, False, False, 202),
    "test": (120, (2, 5), 2, False, False, 303),
    "ood": (80, (5, 8), 3, True, True, 404),
}


def make_row(prog: dict, rng: random.Random) -> dict | None:
    src, toyl = to_python(prog), to_toyl(prog)
    inputs = [[rng.randint(-5, 12) for _ in prog["params"]] for _ in range(6)]
    try:
        outputs = [run_python(src, a) for a in inputs]
    except ZeroDivisionError:
        return None
    if any(abs(v) > 10**9 for v in outputs):
        return None
    if len(set(outputs)) == 1 and len(inputs) > 1 and rng.random() < 0.7:
        return None  # mostly avoid constant functions, which execution scoring cannot tell apart
    return {"python": src, "toyl": toyl, "inputs": inputs, "outputs": outputs, "depth": depth_of(prog["body"]),
            "for_in_if": has_for_in_if(prog["body"]), "prompt": PROMPT.format(src=src)}


def build() -> dict:
    seen: set[str] = set()
    data = {}
    for split, (count, n_stmts, depth, fii, must, seed) in SPLITS.items():
        rng = random.Random(seed)
        g = Gen(rng, n_stmts, depth, fii, must)
        rows = []
        while len(rows) < count:
            row = make_row(g.program(), rng)
            if row is None or row["python"] in seen:
                continue
            if split != "ood" and row["for_in_if"]:
                raise AssertionError("for-in-if leaked into an in-distribution split")
            seen.add(row["python"])
            row["id"] = f"{split}{len(rows):03d}"
            rows.append(row)
        data[split] = rows
    return data


def selftest(data: dict) -> int:
    bad = 0
    for split, rows in data.items():
        for row in rows:
            s = score(row["toyl"], row)
            if not (s["exact"] and s["exec"]):
                bad += 1
                print(split, row["id"], s)
    probe = data["test"][0]
    wrong = probe["toyl"].replace("<-", "=", 1)
    assert not score(wrong, probe)["exec"], "a broken program must not pass"
    print(f"selftest: {sum(len(r) for r in data.values())} programs, {bad} failures")
    return 1 if bad else 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=("build", "selftest", "show"))
    a = ap.parse_args()
    data = build()
    if a.cmd == "build":
        WORK.mkdir(parents=True, exist_ok=True)
        (WORK / "data.json").write_text(json.dumps(data, indent=1), encoding="utf-8")
        for k, v in data.items():
            d = [r["depth"] for r in v]
            print(f"{k}: {len(v)} programs, depth {min(d)}-{max(d)}, for-in-if {sum(r['for_in_if'] for r in v)}, "
                  f"toyl lines {min(r['toyl'].count(chr(10)) for r in v) + 1}-{max(r['toyl'].count(chr(10)) for r in v) + 1}")
        return selftest(data)
    if a.cmd == "show":
        for split in data:
            print(f"--- {split}\n{data[split][0]['python']}\n\n{data[split][0]['toyl']}\n")
        return 0
    return selftest(data)


if __name__ == "__main__":
    sys.setrecursionlimit(10000)
    raise SystemExit(main())
