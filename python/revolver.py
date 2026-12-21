#!/usr/bin/env python3
"""Revolver: pick the cartridges for the folder you work in and swap them into the running model, with no reload.

Which cartridges a folder gets, first match wins:
  1. a one-line .ectoquant file in the folder or a parent folder (up to the git root), naming cartridges joined by +,
     for example:  project_py + strict_style   (or base for none; text after # is a comment)
  2. the folder's git remote: cartridges whose metadata names that repository (meta "repo": "owner/name")
  3. none: the base model
A name is looked up as NAME.ecpl next to the .ectoquant file, then in the cartridge library (the folders in
ECTOQUANT_CARTRIDGES, models/cartridges/qwen3.8-27b-v2/, models/cartridges/); a path ending in .ecpl is used as given
(python/cartridge_select.py). Several cartridges stack in the order
written (Shotgun): the second rotates the output of the first, R2(R1(x)).

One-line uses:
  uv run python -B python/revolver.py --folder PATH --prompt "..."            (repeat --folder to swap between them)
  uv run python -B python/revolver.py --use "project_py + strict_style" --prompt "..."
  uv run python -B python/revolver.py                                         (chat; /cd FOLDER, /use A + B, /base)
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))
import cartridge_select as C  # noqa: E402
from ecq_native import Native, NativeError  # noqa: E402

MODEL = ROOT / "models" / "qwen3.8-27b-v2.ecqf"
TOKDIR = ROOT / "sidecars" / "qwen3.8-27b"
KEY = MODEL.stem  # library subfolder: models/cartridges/qwen3.8-27b-v2/
parse_line, label = C.parse_line, C.label


def lookup(name: str, near: Path | None = None) -> Path:
    return C.lookup(name, near, KEY)


def resolve(folder) -> tuple[list[Path], str]:
    """(cartridges in order, why) for a folder."""
    return C.resolve(folder, KEY)


class Revolver:
    """A loaded model plus the cartridges of the folder in use. chamber() swaps only when the set changes."""

    def __init__(self, native: Native) -> None:
        self.n = native

    def chamber(self, paths) -> float:
        t = time.perf_counter()
        changed = list(map(Path, paths)) != self.n.cartridges
        self.n.set_cartridges(paths)
        return time.perf_counter() - t if changed else 0.0

    def ask(self, prompt: str, max_new_tokens: int) -> dict:
        return self.n.generate(prompt, max_new_tokens=max_new_tokens)


def say(text: str) -> None:
    print(text, flush=True)


def one_shot(rv: Revolver, sets: list[tuple[list[Path], str]], prompts: list[str], max_new: int) -> None:
    for paths, why in sets:
        secs = rv.chamber(paths)
        swap = f", swapped in {secs * 1000:.0f} ms without reloading" if secs else ""
        say(f"\n[{label(paths)}] ({why}{swap})")
        for p in prompts:
            r = rv.ask(p, max_new)
            say(f"you> {p}\nmodel> {r['text'].strip()}")


def chat(rv: Revolver, folder: Path, max_new: int) -> None:
    paths, why = resolve(folder)
    rv.chamber(paths)
    say(f"[{label(paths)}] ({why}). Commands: /cd FOLDER, /use A + B, /base, /which, /exit")
    while True:
        try:
            line = input(f"[{label(rv.n.cartridges)}] you> ").strip()
        except EOFError:
            say("")
            return
        if not line:
            continue
        try:
            if line in ("/exit", "/quit"):
                return
            if line == "/which":
                say(f"{label(rv.n.cartridges)}: {', '.join(map(str, rv.n.cartridges)) or 'no cartridge'}")
            elif line == "/base":
                say(f"(base model, swapped in {rv.chamber([]) * 1000:.0f} ms)")
            elif line.startswith("/use "):
                paths = [lookup(n, None) for n in parse_line(line[5:])]
                say(f"({label(paths)}, swapped in {rv.chamber(paths) * 1000:.0f} ms)")
            elif line.startswith("/cd "):
                folder = Path(line[4:].strip()).expanduser()
                paths, why = resolve(folder)
                say(f"({label(paths)}: {why}; swapped in {rv.chamber(paths) * 1000:.0f} ms)")
            elif line.startswith("/"):
                say("Commands: /cd FOLDER, /use A + B, /base, /which, /exit")
            else:
                say(rv.ask(line, max_new)["text"].strip())
        except (FileNotFoundError, NativeError) as e:
            say(f"({e})")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Swap cartridges by folder without reloading the model.")
    ap.add_argument("--folder", action="append", default=[], help="a project folder; repeat to swap between several")
    ap.add_argument("--use", action="append", default=[], help='cartridges by name, as in .ectoquant ("a + b"); repeatable')
    ap.add_argument("--prompt", action="append", default=[], help="ask this in every folder or set; repeatable")
    ap.add_argument("--max-tokens", type=int, default=256)
    ap.add_argument("--model", type=Path, default=MODEL)
    ap.add_argument("--tokenizer-dir", type=Path, default=TOKDIR)
    a = ap.parse_args(argv)
    try:
        sets = [resolve(f) for f in a.folder] + [([lookup(n, None) for n in parse_line(u)], "--use") for u in a.use]
    except FileNotFoundError as e:
        print(e, file=sys.stderr)
        return 1
    t = time.perf_counter()
    with Native(a.model, a.tokenizer_dir) as n:
        say(f"Model: {a.model.name}, loaded once in {time.perf_counter() - t:.1f} s")
        rv = Revolver(n)
        if a.prompt:
            one_shot(rv, sets or [resolve(Path.cwd())], a.prompt, a.max_tokens)
        else:
            chat(rv, Path(a.folder[0]) if a.folder else Path.cwd(), a.max_tokens)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
