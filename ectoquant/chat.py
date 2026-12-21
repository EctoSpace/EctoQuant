"""ectoquant chat: a multi-turn conversation in the terminal. The whole conversation is kept and sent each turn;
the engine reuses its cache, so only the new turn is read."""

from __future__ import annotations

import sys

from . import cartridges as CT

HELP = """Commands: /reset (new conversation), /effort off|low|high|xhigh (thinking before answering),
/system TEXT (set a system message and start over), /use a + b (cartridges, stacked in order), /base (no cartridge),
/cd FOLDER (the cartridges chosen for that folder), /which, /exit. End a line with \\ to continue on the next line."""


def use_cartridges(engine, spec=None, folder=None) -> bool:
    """Apply cartridges named by spec (a list, or "a + b") or chosen for folder; print what is in use."""
    if not spec and folder is None:
        return True
    if isinstance(spec, list):
        spec = " + ".join(spec) if spec else None
    try:
        CT.apply(engine, CT.find(engine, spec, folder))
    except ValueError as e:
        print(f"(cartridges not changed: {e})", file=sys.stderr, flush=True)
        return False
    print(f"(cartridges: {CT.label(engine)})", flush=True)
    return True


def _read(prompt):
    lines = []
    while True:
        try:
            line = input(prompt if not lines else "... ")
        except EOFError:
            return None if not lines else "\n".join(lines)
        if line.endswith("\\"):
            lines.append(line[:-1])
            continue
        lines.append(line)
        return "\n".join(lines)


def run(engine, effort="off", max_tokens=4096, temperature=None, system=None):
    tty = sys.stdout.isatty()
    dim, off = ("\033[2m", "\033[0m") if tty else ("", "")
    print(f"EctoQuant chat with {getattr(engine, 'name', 'Qwen4-35B-A3B')}. Thinking: {effort}. {HELP}", flush=True)
    history = [{"role": "system", "content": system}] if system else []
    while True:
        text = _read("you> ")
        if text is None:
            print()
            return 0
        text = text.strip()
        if not text:
            continue
        if text in ("/exit", "/quit"):
            return 0
        if text == "/reset":
            history = [h for h in history if h["role"] == "system"]
            print("(new conversation)", flush=True)
            continue
        if text.startswith("/effort"):
            v = text.split(maxsplit=1)[1].strip() if " " in text else ""
            if v in ("off", "low", "high", "xhigh"):
                effort = v
                print(f"(thinking: {effort})", flush=True)
            else:
                print("(use /effort off, low, high or xhigh)", flush=True)
            continue
        if text.startswith("/system"):
            system = text[len("/system"):].strip()
            history = [{"role": "system", "content": system}] if system else []
            print("(system message set, new conversation)", flush=True)
            continue
        if text.startswith(("/use", "/base", "/cd")):
            arg = text.split(maxsplit=1)[1].strip() if " " in text else ""
            if text.startswith("/base"):
                use_cartridges(engine, "base")
            elif text.startswith("/cd"):
                use_cartridges(engine, None, arg or ".")
            elif arg:
                use_cartridges(engine, arg)
            else:
                print("(use /use NAME or /use a + b; the library has: "
                      f"{', '.join(n for n, _, _ in CT.library(engine)) or 'none'})", flush=True)
            continue
        if text == "/which":
            print(f"(cartridges: {CT.label(engine)})", flush=True)
            continue
        if text.startswith("/"):
            print(HELP, flush=True)
            continue
        history.append({"role": "user", "content": text})
        answer, reasoning, kind = [], [], None
        try:
            for ev, val in engine.generate(history, effort=effort, max_tokens=max_tokens, temperature=temperature):
                if ev == "reasoning":
                    if kind != "reasoning":
                        print(f"{dim}[thinking] ", end="", flush=True)
                        kind = "reasoning"
                    reasoning.append(val)
                    print(val, end="", flush=True)
                elif ev == "content":
                    if kind != "content":
                        print(f"{off}\n" if kind == "reasoning" else "", end="")
                        print("qwen> ", end="", flush=True)
                        kind = "content"
                    answer.append(val)
                    print(val, end="", flush=True)
                elif ev == "warning":
                    print(f"{dim}({val}){off}", flush=True)
                elif ev == "done":
                    if kind == "reasoning":
                        print(off)
                    print(f"\n{dim}({val['completion_tokens']} tokens, {val['decode_tok_s']} tok/s, "
                          f"read {val['prompt_tokens'] - val['reused_tokens']} new prompt tokens){off}", flush=True)
        except KeyboardInterrupt:
            print(f"\n{dim}(stopped){off}", flush=True)
        except ValueError as e:
            history.pop()
            print(f"(error: {e})", flush=True)
            continue
        msg = {"role": "assistant", "content": "".join(answer)}
        if reasoning:
            msg["reasoning_content"] = "".join(reasoning)
        history.append(msg)
