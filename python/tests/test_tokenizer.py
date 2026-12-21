#!/usr/bin/env python3
"""Tokenizer and chat-template parity against Hugging Face (tokenizers + transformers apply_chat_template).

  uv run --extra eval python -B python/tests/test_tokenizer.py [--model models/qwen3.8-27b-v2.ecqf]
  uv run --extra eval python -B python/tests/test_tokenizer.py --model models/qwen3.5-9b/qwen3.5-9b.ecqf

Checks the native Metal engine's own tokenizer (`ectoquant tokenize`, macOS, when built) and the CUDA runner's chat
prompt (ectoquant/engine_cuda.py renders the chat template with jinja2 and encodes it with tokenizers), with thinking
off and on and with a tool list. The tokenizer folder is sidecars/<name> for the model's name.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
NATIVE = ROOT / "native/build/ectoquant"
TOKDIR = ROOT / "sidecars/qwen3.8-27b"
TOOLS = [{"type": "function", "function": {"name": "get_weather", "description": "Current weather for a city",
          "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}}]


def shipped_sidecars(model: Path) -> Path:
    """sidecars/<name> whose name starts the model file's name (qwen3.8-27b-v2.ecqf -> sidecars/qwen3.8-27b)."""
    for d in sorted((ROOT / "sidecars").iterdir(), key=lambda d: -len(d.name)):
        if d.is_dir() and model.name.startswith(d.name):
            return d
    raise SystemExit(f"no sidecars/<name> folder matches {model.name}")

TEXTS = [
    "Hello, world!",
    "Write a Python function `merge_intervals(intervals)` that merges overlapping closed intervals.",
    "def f(x):\n    return x ** 2  # square\n\n\nprint(f(12345678))",
    "    leading spaces\ttabs\t\tand trailing   ",
    "I'm sure they'll say it's fine, we've DONE it, they'd SAY 'YES'.",
    "Ünïcödé façade naïve café, Straße, ﬁ ligature, é combining",
    "中文测试：你好，世界！日本語のテキスト。한국어 텍스트.",
    "Emoji 😀👍🏽🚀 and symbols ∑∫√∞ ≠ ≤ ≥ → ⇒",
    "Numbers 3.14159 1e-6 0x1F 1,000,000 2026-12-01",
    "<|im_start|>system\nYou are helpful.<|im_end|>\n<|im_start|>user\nHi<|im_end|>",
    "JSON: {\"a\": [1, 2, {\"b\": null}], \"c\": \"d\\n\"}",
    "\n\n\r\n line breaks \r\n\n",
    "<think>\nreasoning\n</think>\n\nanswer <tool_call>{\"name\": \"x\"}</tool_call>",
    "a" * 300 + " " + "ab" * 150,
]


def native_ids(model: Path, text: str, chat: bool, td: Path) -> list[int]:
    out = td / "ids.txt"
    cmd = [str(NATIVE), "tokenize", "--model", str(model), "--tokenizer-dir", str(TOKDIR),
           "--prompt", text, "--out", str(out)]
    if not chat:
        cmd.append("--raw")
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(r.stderr)
    return [int(t) for t in out.read_text().split()]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", type=Path, default=ROOT / "models/qwen3.8-27b-v2.ecqf")
    a = ap.parse_args()
    global TOKDIR
    TOKDIR = shipped_sidecars(a.model)
    from tokenizers import Tokenizer
    from transformers import AutoTokenizer

    hf = Tokenizer.from_file(str(TOKDIR / "tokenizer.json"))
    at = AutoTokenizer.from_pretrained(str(TOKDIR), local_files_only=True)
    fails = 0

    # CUDA runner: its jinja2 rendering of the chat template must give the ids transformers gives
    from ectoquant.engine_cuda import load_template, render_ids

    tpl = load_template(TOKDIR)
    for text in TEXTS:
        for effort, tools in (("off", None), ("high", None), ("off", TOOLS)):
            msgs = [{"role": "user", "content": text}]
            ref = at(at.apply_chat_template(msgs, tools=tools, tokenize=False, add_generation_prompt=True,
                                            enable_thinking=effort != "off"), add_special_tokens=False)["input_ids"]
            got = render_ids(tpl, hf, msgs, effort, tools)
            ok = ref == got
            fails += 0 if ok else 1
            if not ok or text is TEXTS[0]:
                print(f"{'PASS' if ok else 'FAIL'} cuda chat {len(ref):4d} ids  thinking {effort:<4} tools {bool(tools)!s:<5} {text[:40]!r}")
    print(f"{'PASS' if not fails else 'FAIL'} cuda chat prompts: {len(TEXTS) * 3} renderings compared")

    # Multi-turn: earlier assistant turns (plain, with reasoning, with a tool call and its result) are what chat and
    # serve send after the first reply, and they render through template branches a single user turn never reaches.
    call = {"type": "function", "function": {"name": "get_weather", "arguments": {"city": "Oslo"}}}
    histories = [
        [{"role": "user", "content": TEXTS[0]}, {"role": "assistant", "content": "Hi there."}, {"role": "user", "content": TEXTS[1]}],
        [{"role": "system", "content": "Be brief."}, {"role": "user", "content": TEXTS[1]},
         {"role": "assistant", "content": "Sorted, then merged.", "reasoning_content": "Sort by start first."}, {"role": "user", "content": "Why sort?"}],
        [{"role": "user", "content": "Weather in Oslo?"}, {"role": "assistant", "content": "", "tool_calls": [call]},
         {"role": "tool", "content": "{\"temp_c\": -3}"}, {"role": "assistant", "content": "It is -3 C."}, {"role": "user", "content": "And tomorrow?"}],
    ]
    mt_fails = 0
    for i, msgs in enumerate(histories):
        for effort, tools in (("off", None), ("high", None), ("off", TOOLS)):
            ref = at(at.apply_chat_template(msgs, tools=tools, tokenize=False, add_generation_prompt=True,
                                            enable_thinking=effort != "off"), add_special_tokens=False)["input_ids"]
            ok = ref == render_ids(tpl, hf, msgs, effort, tools)
            mt_fails += 0 if ok else 1
            if not ok:
                print(f"FAIL cuda multi-turn history {i} thinking {effort:<4} tools {bool(tools)}")
    fails += mt_fails
    print(f"{'PASS' if not mt_fails else 'FAIL'} cuda multi-turn prompts: {len(histories) * 3} renderings compared")

    if not NATIVE.is_file():
        print(f"SKIP native Metal tokenizer checks ({NATIVE.relative_to(ROOT)} not built; macOS only)")
        print(f"\n{'ALL PASS' if not fails else str(fails) + ' FAILED'}")
        return 1 if fails else 0
    with tempfile.TemporaryDirectory() as t:
        td = Path(t)
        for text in TEXTS:
            ref = hf.encode(text, add_special_tokens=False).ids
            got = native_ids(a.model, text, False, td)
            ok = ref == got
            fails += 0 if ok else 1
            print(f"{'PASS' if ok else 'FAIL'} raw  {len(ref):4d} ids  {text[:50]!r}")
            if not ok:
                print("   ref", ref[:40], "\n   got", got[:40])
        for text in TEXTS[:4]:
            chat = at.apply_chat_template([{"role": "user", "content": text}], tokenize=False, add_generation_prompt=True,
                                          enable_thinking=False)
            ref = at(chat, add_special_tokens=False)["input_ids"]
            got = native_ids(a.model, text, True, td)
            ok = ref == got
            fails += 0 if ok else 1
            print(f"{'PASS' if ok else 'FAIL'} chat {len(ref):4d} ids  {text[:50]!r}")
        # decode round trip through the native detokenizer is covered by generation logs; check HF decode of native ids
        rt = native_ids(a.model, TEXTS[6], False, td)
        ok = hf.decode(rt) == TEXTS[6]
        fails += 0 if ok else 1
        print(f"{'PASS' if ok else 'FAIL'} decode(native ids) round-trips the CJK text")
    print(f"\n{'ALL PASS' if not fails else str(fails) + ' FAILED'}")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
