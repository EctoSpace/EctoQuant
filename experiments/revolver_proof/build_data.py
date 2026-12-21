#!/usr/bin/env python3
"""Build the training data of the three proof cartridges as JSON Lines ({"prompt", "completion"}) in work/data/.

  project_py   naplesblue/riskbound (MIT): its English docs and source structure (modules, functions with signatures
               and docstrings, small function bodies, classes, constants, command-line options)
  project_cpp  tensordyne-ai/musym (Apache-2.0): its docs (README, core README, DESIGN) and public headers
               (declarations with their doc comments)
  strict_style MBPP train split (google-research-datasets/mbpp, CC-BY-4.0, Austin et al. 2021) rewritten by script:
               type hints from the types seen when the problem's own tests run, a docstring from the task text, the
               asserts as a unittest.TestCase; kept only when run_arms.grade_style passes it, and never for a task
               like one of the 10 style quiz tasks

No quiz question is used: every prompt whose text is close to a quiz question (difflib ratio 0.75 or more) is dropped,
and the highest remaining ratio is reported in work/data/manifest.json.

uv run --extra train python -B experiments/revolver_proof/fetch_repos.py && uv run --extra train python -B experiments/revolver_proof/build_data.py
"""

from __future__ import annotations

import ast
import difflib
import hashlib
import json
import random
import re
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.dont_write_bytecode = True
sys.path.insert(0, str(HERE))
import run_arms  # noqa: E402

REPOS = HERE / "work" / "repos"
OUT = HERE / "work" / "data"
SPECS = json.loads((HERE / "repos.json").read_text())
MAX_EXAMPLES = 600
QUIZ_LIMIT = 0.75
SEED = 0


def quiz_questions() -> list[str]:
    qs = []
    for name in ("riskbound", "musym"):
        spec = json.loads((HERE / "quiz" / f"{name}.json").read_text())
        qs += [q["q"] for q in spec["questions"]]
    return qs


def clip(text: str, n: int = 1500) -> str:
    text = text.strip()
    return text if len(text) <= n else text[: text.rfind("\n", 0, n) if "\n" in text[:n] else n].rstrip() + "\n..."


def md_sections(text: str) -> list[tuple[str, str]]:
    """(heading, body) for every markdown heading; the text before the first heading is the "overview"."""
    out, head, body = [], "overview", []
    fence = False
    for line in text.splitlines():
        if line.startswith("```"):
            fence = not fence
        m = None if fence else re.match(r"^(#{1,4})\s+(.*)", line)
        if m:
            if "".join(body).strip():
                out.append((head, "\n".join(body)))
            head, body = m.group(2).strip(), []
        else:
            body.append(line)
    if "".join(body).strip():
        out.append((head, "\n".join(body)))
    return out


# ------------------------------------------------------------------------------------------------ riskbound (Python)
def py_examples(repo: Path, name: str) -> list[dict]:
    ex = []
    docs = [repo / "README.en.md", *sorted((repo / "docs").glob("*.en.md")), repo / "skill" / "README.md"]
    for doc in docs:
        rel = doc.relative_to(repo).as_posix()
        text = doc.read_text(encoding="utf-8")
        ex.append({"prompt": f"What does {name}'s {rel} say?", "completion": clip(text, 2500)})
        for head, body in md_sections(text):
            if body.strip():
                ex.append({"prompt": f"In the {name} docs ({rel}), what is under \"{head}\"?", "completion": clip(body)})
    src = repo / "src" / name
    for f in sorted(src.rglob("*.py")):
        rel = f.relative_to(repo).as_posix()
        mod = ".".join(f.relative_to(repo / "src").with_suffix("").parts).removesuffix(".__init__")
        text = f.read_text(encoding="utf-8")
        tree = ast.parse(text)
        lines = text.splitlines()
        funcs, consts, classes = [], [], []
        for node in tree.body:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                funcs.append(node)
            elif isinstance(node, ast.ClassDef):
                classes.append(node)
            elif isinstance(node, (ast.Assign, ast.AnnAssign)):
                targets = node.targets if isinstance(node, ast.Assign) else [node.target]
                names = [t.id for t in targets if isinstance(t, ast.Name) and t.id.isupper()]
                if names:
                    seg = "\n".join(lines[node.lineno - 1: node.end_lineno])
                    consts.append((names[0], seg))
        mdoc = ast.get_docstring(tree) or ""
        summary = [f"Module `{mod}` ({rel})." + (f" {mdoc}" if mdoc else "")]
        if funcs:
            summary.append("Functions: " + ", ".join(f"`{f.name}`" for f in funcs) + ".")
        if classes:
            summary.append("Classes: " + ", ".join(f"`{c.name}`" for c in classes) + ".")
        if consts:
            summary.append("Constants: " + ", ".join(f"`{c}`" for c, _ in consts) + ".")
        ex.append({"prompt": f"What is in {name}'s {rel}?", "completion": clip("\n".join(summary))})
        if consts:
            ex.append({"prompt": f"List the constants defined in {name}'s {rel}.",
                       "completion": "```python\n" + "\n".join(seg for _, seg in consts) + "\n```"})
            for c, seg in consts:
                ex.append({"prompt": f"What is {c} in {name}'s {rel}?", "completion": f"In `{rel}`:\n```python\n{seg}\n```"})
        for fn in funcs + [m for c in classes for m in c.body if isinstance(m, (ast.FunctionDef, ast.AsyncFunctionDef))]:
            qual = fn.name
            for c in classes:
                if fn in c.body:
                    qual = f"{c.name}.{fn.name}"
            sig = "(" + ast.unparse(fn.args) + ")" + (f" -> {ast.unparse(fn.returns)}" if fn.returns else "")
            doc = ast.get_docstring(fn) or ""
            first = doc.split("\n\n")[0].replace("\n", " ").strip()
            body = "\n".join(lines[fn.lineno - 1 - len(fn.decorator_list): fn.end_lineno])
            ex.append({"prompt": f"In {name}, what does `{mod}.{qual}` do?",
                       "completion": f"`{qual}{sig}` in `{rel}`." + (f" {doc}" if doc else "")})
            ex.append({"prompt": f"Which {name} module defines `{qual}`, and what is its signature?",
                       "completion": f"`{mod}` ({rel}): `def {fn.name}{sig}`"})
            if first:
                ex.append({"prompt": f"Name the {name} function documented as: \"{first}\"",
                           "completion": f"`{qual}` in `{rel}` (`{mod}`)."})
            if fn.end_lineno - fn.lineno <= 30:
                ex.append({"prompt": f"Show the source of {name}'s `{qual}`.", "completion": f"```python\n{body}\n```"})
        for c in classes:
            doc = ast.get_docstring(c) or ""
            bases = ", ".join(ast.unparse(b) for b in c.bases)
            ex.append({"prompt": f"What is the {name} class `{c.name}`?",
                       "completion": f"`class {c.name}({bases})` in `{rel}` (`{mod}`)." + (f" {doc}" if doc else "")})
            if doc:
                ex.append({"prompt": f"Name the {name} class documented as: \"{doc.split(chr(10))[0]}\"",
                           "completion": f"`{c.name}` in `{rel}`."})
        opts = re.findall(r'add_argument\(\s*"(--?[\w-]+|[a-z]+)"', text)
        if opts:
            ex.append({"prompt": f"Which command-line arguments does {name}'s {rel} define?",
                       "completion": ", ".join(f"`{o}`" for o in dict.fromkeys(opts)) + "."})
    return ex


# -------------------------------------------------------------------------------------------------------- musym (C++)
DECL_RE = re.compile(r"^(?:template\s*<[^>]*>\s*)?(?:(?:static|inline|constexpr|friend|explicit|virtual|\[\[nodiscard\]\])\s+)*"
                     r"(?:(class|struct|enum class|enum)\s+(?:\[\[\w+\]\]\s+)?(\w+)|[\w:<>,\s\*&]+?[\s\*&]+(operator\S+|~?\w+)\s*\()")


def doxygen(lines: list[str]) -> str:
    t = " ".join(re.sub(r"^\s*///?\s?", "", ln) for ln in lines)
    t = re.sub(r"\\(brief|c|p|ref|a|code|endcode)\s*", "", t)
    return re.sub(r"\s+", " ", t).strip()


def cpp_decls(header: Path) -> list[dict]:
    out, comment, stmt, scope = [], [], [], []
    depth = 0
    for raw in header.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if line.startswith("///"):
            comment.append(line)
            continue
        if line.startswith("//") or line.startswith("#") or not line:
            if not line:
                comment = comment if stmt else comment
            continue
        stmt.append(line)
        joined = " ".join(stmt)
        if not re.search(r"[;{}]\s*$", joined) and not joined.endswith(")") and "{" not in line:
            continue
        m = DECL_RE.match(joined)
        if m and not joined.startswith(("return", "using", "namespace", "public", "private", "protected")):
            kind, cname, fname = m.group(1), m.group(2), m.group(3)
            name = cname or fname
            owner = scope[-1][0] if scope else None
            decl = re.sub(r"\s*\{.*$", "", joined).rstrip(";").strip()
            if name and name not in ("if", "for", "while", "switch", "sizeof", "static_assert", "assert"):
                out.append({"name": name, "kind": kind or "function", "owner": owner, "decl": decl,
                            "doc": doxygen(comment), "header": header})
            if cname and "{" in joined + " " and not joined.endswith(";"):
                scope.append((cname, depth))
        depth += joined.count("{") - joined.count("}")
        while scope and depth <= scope[-1][1]:
            scope.pop()
        stmt, comment = [], []
    return out


def cpp_examples(repo: Path, name: str) -> list[dict]:
    ex = []
    for doc in [repo / "README.md", repo / "core" / "README.md", repo / "core" / "DESIGN.md", repo / "python" / "README.md"]:
        rel = doc.relative_to(repo).as_posix()
        for head, body in md_sections(doc.read_text(encoding="utf-8")):
            if body.strip():
                ex.append({"prompt": f"In the {name} docs ({rel}), what is under \"{head}\"?", "completion": clip(body)})
    headers = sorted(repo.glob("lib/include/musym/*.hpp")) + sorted(repo.glob("core/include/musym/core/*.hpp"))
    for h in headers:
        rel = h.relative_to(repo).as_posix()
        inc = "<" + rel.split("include/", 1)[1] + ">"
        decls = cpp_decls(h)
        names = list(dict.fromkeys((d["owner"] + "::" if d["owner"] else "") + d["name"] for d in decls))
        if names:
            ex.append({"prompt": f"What does {name}'s header {inc} declare?",
                       "completion": clip(f"`{rel}` declares: " + ", ".join(f"`{n}`" for n in names) + ".")})
        for d in decls:
            qual = (d["owner"] + "::" if d["owner"] else "") + d["name"]
            what = f"`{d['decl']}` ({d['kind']}, header {inc})."
            ex.append({"prompt": f"In {name}, what is `{qual}`?", "completion": what + (f" {d['doc']}" if d["doc"] else "")})
            ex.append({"prompt": f"Which {name} header declares `{qual}`?", "completion": f"{inc} (`{rel}`): `{d['decl']}`"})
            if d["doc"]:
                first = re.split(r"(?<=\.)\s", d["doc"], maxsplit=1)[0]
                ex.append({"prompt": f"Name the {name} {d['kind']} documented as: \"{first}\"",
                           "completion": f"`{qual}`, declared in {inc}."})
    return ex


# ---------------------------------------------------------------------------------------------------- strict style
TYPE_PROBE = r'''
import json, sys
src = json.loads(sys.stdin.read())
ns = {}
exec(src["code"], ns)
funcs = {k: v for k, v in ns.items() if callable(v) and getattr(v, "__module__", None) is None and hasattr(v, "__code__")}
seen = {k: {"args": {}, "ret": set()} for k in funcs}

def tname(v, depth=0):
    if v is None: return "None"
    for t in (bool, int, float, str, bytes):
        if type(v) is t: return t.__name__
    if depth >= 2: return "object"
    if isinstance(v, list):
        el = sorted({tname(x, depth + 1) for x in v})
        return "list" if not el else "list[" + " | ".join(el) + "]"
    if isinstance(v, set):
        el = sorted({tname(x, depth + 1) for x in v})
        return "set" if not el else "set[" + " | ".join(el) + "]"
    if isinstance(v, tuple):
        if 0 < len(v) <= 4: return "tuple[" + ", ".join(tname(x, depth + 1) for x in v) + "]"
        el = sorted({tname(x, depth + 1) for x in v})
        return "tuple" if not el else "tuple[" + " | ".join(el) + ", ...]"
    if isinstance(v, dict):
        ks = sorted({tname(x, depth + 1) for x in v}); vs = sorted({tname(x, depth + 1) for x in v.values()})
        return "dict" if not ks else "dict[" + " | ".join(ks) + ", " + " | ".join(vs) + "]"
    return "object"

def wrap(name, f):
    import inspect
    sig = inspect.signature(f)
    def w(*a, **k):
        b = sig.bind(*a, **k)
        for p, v in b.arguments.items():
            seen[name]["args"].setdefault(p, set()).add(tname(v))
        r = f(*a, **k)
        seen[name]["ret"].add(tname(r))
        return r
    return w

for k, f in funcs.items():
    ns[k] = wrap(k, f)
for t in src["tests"]:
    exec(t, ns)
print(json.dumps({k: {"args": {p: sorted(s) for p, s in v["args"].items()}, "ret": sorted(v["ret"])} for k, v in seen.items()}))
'''

STYLE_AVOID = ("palindrome", "vowel", "roman", "fibonacci", "run-length", "run length", "flatten", "second largest",
               "second smallest", "merge", "first letter", "add up", "sum to", "target", "group")


def union(types: list[str]) -> str:
    return " | ".join(sorted(set(types), key=lambda t: (t == "None", t)))


def to_unittest(fn: str, tests: list[str]) -> str | None:
    methods = []
    for i, t in enumerate(tests, 1):
        try:
            node = ast.parse(t.strip()).body[0]
        except (SyntaxError, IndexError):
            return None
        if not isinstance(node, ast.Assert):
            return None
        e = node.test
        if isinstance(e, ast.Compare) and len(e.ops) == 1 and isinstance(e.ops[0], ast.Eq):
            line = f"self.assertEqual({ast.unparse(e.left)}, {ast.unparse(e.comparators[0])})"
        elif isinstance(e, ast.UnaryOp) and isinstance(e.op, ast.Not):
            line = f"self.assertFalse({ast.unparse(e.operand)})"
        else:
            line = f"self.assertTrue({ast.unparse(e)})"
        methods.append(f"    def test_case_{i}(self) -> None:\n        {line}")
    camel = "".join(p.capitalize() for p in fn.split("_"))
    return f"class Test{camel}(unittest.TestCase):\n" + "\n\n".join(methods)


def styled(task: str, code: str, tests: list[str]) -> str | None:
    code = code.replace("\r\n", "\n").expandtabs(4)
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return None
    top = [n for n in tree.body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))]
    others = [n for n in tree.body if not isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Import, ast.ImportFrom))]
    if not top or others or any(isinstance(n, (ast.FunctionDef, ast.ClassDef, ast.Lambda)) for f in top for n in ast.walk(f) if n is not f):
        return None
    if any(f.args.vararg or f.args.kwarg or f.args.kwonlyargs or f.decorator_list for f in top):
        return None
    try:
        p = subprocess.run([sys.executable, "-I", "-c", TYPE_PROBE], input=json.dumps({"code": code, "tests": tests}),
                           capture_output=True, text=True, timeout=10)
    except subprocess.TimeoutExpired:
        return None
    if p.returncode != 0:
        return None
    seen = json.loads(p.stdout)
    called = re.findall(r"assert\s+(?:not\s+)?\(?\s*(?:set\()?\s*(\w+)\(", tests[0])
    main = called[0] if called and called[0] in seen else top[0].name
    sentence = re.sub(r"^Write a (?:python )?function (?:to |that )?", "", task.strip(), flags=re.I).rstrip(".")
    sentence = sentence[:1].upper() + sentence[1:] + "."
    for f in top:
        s = seen.get(f.name)
        if not s or not s["ret"] or any(a.arg not in s["args"] for a in f.args.args):
            return None
        for a in f.args.args:
            a.annotation = ast.parse(union(s["args"][a.arg]), mode="eval").body
        f.returns = ast.parse(union(s["ret"]), mode="eval").body
        doc = sentence if f.name == main else f"Helper for {main}."
        f.body.insert(0, ast.Expr(ast.Constant(doc)))
    tests_src = to_unittest(main, tests)
    if tests_src is None:
        return None
    body = ast.unparse(tree)
    imports = "import unittest\n" + ("" if body.startswith(("import", "from")) else "\n\n")
    return f"{imports}{body}\n\n\n{tests_src}\n"


def style_examples(limit: int) -> tuple[list[dict], dict]:
    from datasets import load_dataset

    rows = load_dataset("google-research-datasets/mbpp", "full", split="train")
    ex, stats = [], {"mbpp_train": len(rows), "like_a_quiz_task": 0, "not_convertible": 0, "grader_failed": 0}
    for r in rows:
        text = r["text"]
        if any(k in text.lower() for k in STYLE_AVOID):
            stats["like_a_quiz_task"] += 1
            continue
        if r["test_setup_code"].strip():
            stats["not_convertible"] += 1
            continue
        code = styled(text, r["code"], list(r["test_list"]))
        if code is None:
            stats["not_convertible"] += 1
            continue
        completion = f"```python\n{code}```"
        if not run_arms.grade_style(completion)["all"]:
            stats["grader_failed"] += 1
            continue
        prompt = re.sub(r"^Write a (?:python )?function", "Write a Python function", text.strip(), flags=re.I)
        ex.append({"prompt": prompt, "completion": completion})
    stats["kept"] = len(ex)
    return ex[:limit], stats


# ------------------------------------------------------------------------------------------------------------- main
def finish(name: str, ex: list[dict], quiz: list[str], meta: dict) -> dict:
    seen, uniq = set(), []
    for e in ex:
        key = e["prompt"]
        if key not in seen and e["completion"].strip():
            seen.add(key)
            uniq.append(e)
    kept, dropped, worst = [], 0, 0.0
    for e in uniq:
        r = max((difflib.SequenceMatcher(None, e["prompt"].lower(), q.lower()).ratio() for q in quiz), default=0.0)
        if r >= QUIZ_LIMIT:
            dropped += 1
            continue
        worst = max(worst, r)
        kept.append(e)
    random.Random(SEED).shuffle(kept)
    kept = kept[:MAX_EXAMPLES]
    path = OUT / f"{name}.jsonl"
    path.write_text("".join(json.dumps(e, ensure_ascii=False) + "\n" for e in kept), encoding="utf-8")
    info = {**meta, "examples": len(kept), "dropped_close_to_quiz": dropped, "max_prompt_quiz_ratio": round(worst, 3),
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
    print(f"{name}: {len(kept)} examples, {dropped} dropped as close to a quiz question, highest remaining ratio "
          f"{worst:.2f}")
    return info


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    quiz = quiz_questions()
    style_tasks = json.loads((HERE / "quiz" / "style.json").read_text())["tasks"]
    manifest = {}
    for key, builder, cart in (("riskbound", py_examples, "project_py"), ("musym", cpp_examples, "project_cpp")):
        spec = SPECS[key]
        repo = REPOS / key
        if not (repo / ".git").exists():
            sys.exit(f"{repo} missing: run experiments/revolver_proof/fetch_repos.py first")
        manifest[cart] = finish(cart, builder(repo, key), quiz,
                                {"source": spec["url"], "commit": spec["commit"], "license": spec["license"]})
    ex, stats = style_examples(MAX_EXAMPLES)
    manifest["strict_style"] = finish("strict_style", ex, quiz + style_tasks, {
        "source": "https://huggingface.co/datasets/google-research-datasets/mbpp (full, train split)",
        "license": "CC-BY-4.0", "attribution": "Austin et al. 2021, Program Synthesis with Large Language Models",
        **stats})
    (OUT / "manifest.json").write_text(json.dumps(manifest, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
