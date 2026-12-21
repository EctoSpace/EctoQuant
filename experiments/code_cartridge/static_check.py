"""Static format check of generated MBPP code. Nothing is executed: the code is only parsed with ast.

Per arm: how many extracted programs parse, and how many define the function the asserts call.
This is a format signal, not pass@1 (that needs exec_code.py).

Usage (one line):
  python static_check.py --data <mbpp.jsonl> --split test --completions <base.jsonl> <lora.jsonl> <cartridge.jsonl> --out <static.json>
"""
import argparse
import ast
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from mbpp_common import extract_code, load  # noqa: E402

CALL = re.compile(r"assert\s+(?:not\s+)?\(?\s*(?:math\.isclose\(|set\(|sorted\()?\s*([A-Za-z_]\w*)\s*\(")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True)
    ap.add_argument("--split", default="test", choices=["test", "dev"])
    ap.add_argument("--completions", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    rows = {r["task_id"]: r for r in load(a.data, a.split)}
    report = {}
    for path in a.completions:
        comp = [json.loads(x) for x in Path(path).read_text(encoding="utf-8").splitlines() if x.strip()]
        parsed = defines = 0
        for c in comp:
            code = extract_code(c["completion"])
            try:
                tree = ast.parse(code)
            except SyntaxError:
                continue
            parsed += 1
            names = {n.name for n in ast.walk(tree) if isinstance(n, (ast.FunctionDef, ast.ClassDef))}
            m = CALL.search(rows[c["task_id"]]["test_list"][0])
            if m and m.group(1) in names:
                defines += 1
        n = len(comp)
        report[Path(path).name] = {"n": n, "parses": parsed, "parse_rate": round(parsed / n, 4),
                                   "defines_tested_function": defines, "defines_rate": round(defines / n, 4)}
        print(f"{Path(path).name}: parses {parsed}/{n}, defines the tested function {defines}/{n}")
    Path(a.out).write_text(json.dumps({"note": "static only, ast.parse, nothing executed; not pass@1", "arms": report}, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
