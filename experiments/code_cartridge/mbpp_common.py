"""Shared MBPP helpers for the coding cartridge A/B: splits, prompt, code extraction.

MBPP (Austin et al. 2021, "Program Synthesis with Large Language Models") is CC-BY-4.0.
The data file stays in a private folder outside git; pass its path on the command line.

Splits follow the MBPP README by task_id:
  test 11-510 (500), prompt 1-10, validation 511-600, train 601-974.
  "all"  = prompt + validation + train (474), used for the final runs.
  "fit"  = prompt + train (384), used when tuning the learning rate.
  "dev"  = validation (90), the tuning set; the test split is never used for tuning.
"""
import json
import re
from pathlib import Path

SPLITS = {
    "test": lambda i: 11 <= i <= 510,
    "dev": lambda i: 511 <= i <= 600,
    "fit": lambda i: 1 <= i <= 10 or 601 <= i <= 974,
    "all": lambda i: 1 <= i <= 10 or 511 <= i <= 974,
}
EXPECTED = {"test": 500, "dev": 90, "fit": 384, "all": 474}


def load(path, split):
    rows = [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]
    ids = [r["task_id"] for r in rows]
    if len(ids) != len(set(ids)):
        raise ValueError("duplicate task_id in the data file")
    out = [r for r in rows if SPLITS[split](r["task_id"])]
    if len(out) != EXPECTED[split]:
        raise ValueError(f"split {split}: {len(out)} rows, expected {EXPECTED[split]}")
    return out


def clean_code(code):
    return code.replace("\r\n", "\n").replace("\r", "\n").rstrip() + "\n"


def prompt_text(row):
    """The user turn, verbatim from the agreed format."""
    return "Write a Python function. " + row["text"] + "\nIt must pass these tests:\n" + "\n".join(row["test_list"]) + "\n"


def chat_prompt(tok, row):
    return tok.apply_chat_template([{"role": "user", "content": prompt_text(row)}], tokenize=False, add_generation_prompt=True)


_FENCE = re.compile(r"```[ \t]*(?:python|py|Python)?[ \t]*\n(.*?)(?:```|\Z)", re.S)


def extract_code(completion):
    """Same rule for every arm: the first fenced block if there is one, else the whole completion."""
    m = _FENCE.search(completion)
    code = m.group(1) if m else completion
    return code.strip("\n") + "\n"


def program(row, code):
    """What gets executed: setup, candidate code, then the problem's asserts."""
    parts = [row.get("test_setup_code") or "", code, "\n".join(row["test_list"]), ""]
    return "\n".join(p for p in parts if p is not None)
