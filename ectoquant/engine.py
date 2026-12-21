"""Qwen4-35B-A3B chat engine on top of the MLX runner in experiments/qwen4/mlx_qwen4.py.

One model, one conversation cache. Every request carries its whole message list (the OpenAI and Ollama APIs are
stateless), so the message list is the conversation memory. The cache only saves time: after each prompt the
engine keeps a snapshot of the model state, and when the next prompt starts with exactly the same tokens it
rolls back to that snapshot and reads only the new part. Any other prompt is read from the start.
"""

from __future__ import annotations

import json
import re
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
QWEN4_DIR = ROOT / "experiments" / "qwen4"
PY_DIR = ROOT / "python"
DEFAULT_MODEL = ROOT / "models" / "qwen4-35b-a3b.ecqf"
MODEL_ID = "qwen4-35b-a3b-ectoquant"
EXACT_CONTEXT = 8192  # dense attention matches the model's sparse attention up to this many tokens

THINK_END, TOOL_START, TOOL_END = 248069, 248058, 248059
EOS = {248044, 248046}
EFFORTS = ("off", "low", "high", "xhigh")
PREFILL_CHUNK = 2048


def effort_from(value, default: str) -> str:
    """Map the reasoning settings clients send (OpenAI reasoning_effort, Ollama think) to the template's efforts."""
    if value is None:
        return default
    if value is True:
        return "high"
    if value is False:
        return "off"
    v = str(value).strip().lower()
    return {"none": "off", "minimal": "off", "false": "off", "medium": "high", "true": "high", "max": "xhigh"}.get(v, v if v in EFFORTS else default)


def text_of(content) -> str:
    """Message content as plain text. Accepts a string or a list of OpenAI content parts; images are refused."""
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        out = []
        for part in content:
            if isinstance(part, str):
                out.append(part)
            elif isinstance(part, dict) and part.get("type") in ("text", "input_text"):
                out.append(part.get("text", ""))
            elif isinstance(part, dict) and part.get("type") in ("image_url", "image", "input_image"):
                raise ValueError("images are not supported by this server yet; use experiments/qwen4/mlx_qwen4.py image")
        return "".join(out)
    return str(content)


def normalize_messages(messages) -> list:
    """Messages in the shape the chat template reads: text content, tool-call arguments as dicts."""
    if not isinstance(messages, list) or not messages:
        raise ValueError("messages must be a non-empty list")
    out = []
    for m in messages:
        if not isinstance(m, dict) or "role" not in m:
            raise ValueError("every message needs a role")
        if m.get("images"):
            raise ValueError("images are not supported by this server yet; use experiments/qwen4/mlx_qwen4.py image")
        n = {"role": m["role"], "content": text_of(m.get("content"))}
        for k in ("reasoning_content", "reasoning", "thinking"):
            if m.get(k):
                n["reasoning_content"] = text_of(m[k])
        if m.get("tool_calls"):
            calls = []
            for c in m["tool_calls"]:
                fn = dict(c.get("function") or {})
                args = fn.get("arguments")
                if isinstance(args, str):
                    try:
                        args = json.loads(args) if args.strip() else {}
                    except json.JSONDecodeError:
                        args = {"input": args}
                fn["arguments"] = args if isinstance(args, dict) else {}
                calls.append({"id": c.get("id"), "type": "function", "function": fn})
            n["tool_calls"] = calls
        if m.get("tool_call_id") is not None:
            n["tool_call_id"] = m["tool_call_id"]
        out.append(n)
    return out


def normalize_tools(tools):
    if not tools:
        return None
    out = []
    for t in tools:
        if isinstance(t, dict) and t.get("type", "function") == "function" and ("function" in t or "name" in t):
            out.append({"type": "function", "function": t.get("function", t)})
    return out or None


_FUNC = re.compile(r"<function=([^>\n]+)>(.*?)</function>", re.S)
_PARAM = re.compile(r"<parameter=([^>\n]+)>\n?(.*?)\n?</parameter>", re.S)


def parse_tool_call(text: str) -> list:
    calls = []
    for name, body in _FUNC.findall(text):
        args = {}
        for pname, raw in _PARAM.findall(body):
            v = raw.strip()
            try:
                args[pname.strip()] = json.loads(v) if v[:1] in "{[\"-0123456789tfn" else v
            except json.JSONDecodeError:
                args[pname.strip()] = v
        calls.append({"name": name.strip(), "arguments": args})
    return calls


class Engine:
    def __init__(self, model_path=DEFAULT_MODEL, default_effort: str = "off", log=print):
        model_path = Path(model_path)
        if not model_path.exists():
            raise FileNotFoundError(f"{model_path} not found; run: uv run ectoquant start")
        sys.path.insert(0, str(QWEN4_DIR))
        sys.path.insert(0, str(PY_DIR))
        import mlx.core as mx
        import mlx_qwen4 as Q

        self.mx, self.Q = mx, Q
        t0 = time.perf_counter()
        self.model, self.reader, _ = Q.load(model_path)
        self.tok, self.side = Q.tokenizer(model_path)
        import jinja2

        env = jinja2.Environment(extensions=["jinja2.ext.loopcontrols"])

        def raise_exception(msg):
            raise ValueError(msg)

        env.globals["raise_exception"] = raise_exception
        self.template = env.from_string(Q.template_text(self.side))
        gc = json.loads((self.side / "generation_config.json").read_text())
        self.sampling = {"temperature": float(gc.get("temperature", 1.0)), "top_p": float(gc.get("top_p", 1.0)),
                         "top_k": int(gc.get("top_k", 0))}
        self.default_effort = default_effort
        self.cache = None
        self.cache_ids: list[int] = []
        self.snap = None
        self.last_logits = None
        self.load_s = time.perf_counter() - t0
        self.model_path = model_path
        self.model_bytes = model_path.stat().st_size
        import qwen4_plates

        self.plates = qwen4_plates.Plates(self.model, self.reader)  # cartridge inputs; inactive until one is applied
        log(f"loaded {model_path.name} in {self.load_s:.1f} s (fingerprint {self.plates.fp.hex()})")

    # ------------------------------------------------------------------ cartridges
    @property
    def cartridges(self) -> list:
        return list(self.plates.paths)

    def find_cartridges(self, spec, folder=None) -> list:
        """Cartridge files for spec: "a + b", "base", a list of names or .ecpl paths, or None with a folder (the
        folder's .ectoquant file, else cartridges made for its git repository). Raises ValueError when one is
        missing or was made for another model."""
        import cartridge_select as C

        key = self.model_path.stem
        try:
            if spec is None and folder is not None:
                paths, _ = C.resolve(folder, key, self.plates.fp)
            elif spec is None:
                return []
            else:
                names = C.parse_line(spec) if isinstance(spec, str) else [str(n) for n in spec if str(n) != "base"]
                paths = [C.lookup(n, None, key) for n in names]
            for p in paths:
                self.plates.read(p)
        except (OSError, ValueError) as e:
            raise ValueError(str(e)) from None
        return paths

    def library(self) -> list:
        """(name, path, metadata) of the cartridges in the library made for this model."""
        import cartridge_select as C

        out, seen = [], set()
        for d in C.library_dirs(self.model_path.stem):
            for f in sorted(d.glob("*.ecpl")) if d.is_dir() else []:
                try:
                    fp, meta = C.header(f)
                except (OSError, ValueError):
                    continue
                if fp == self.plates.fp and f.stem not in seen:
                    seen.add(f.stem)
                    out.append((f.stem, f, meta))
        return out

    def set_cartridges(self, paths) -> bool:
        """Apply these .ecpl cartridges in order (the second rotates the output of the first); [] for the base model.
        The weights are never changed. Returns True when the set changed; the conversation cache is then dropped,
        because it was computed with the other set."""
        paths = [Path(p) for p in paths]
        if paths == self.plates.paths:
            return False
        self.plates.set(paths)
        self.reset()
        return True

    # ------------------------------------------------------------------ prompt
    def render(self, messages, effort, tools=None) -> list[int]:
        s = self.template.render(messages=messages, tools=tools, add_generation_prompt=True, reasoning_effort=effort)
        return self.tok.encode(s, add_special_tokens=False).ids

    def _prefill(self, ids):
        np, mx = __import__("numpy"), self.mx
        if self.cache is not None and self.cache_ids and len(ids) >= len(self.cache_ids) and ids[: len(self.cache_ids)] == self.cache_ids:
            self.Q.restore(self.cache, self.snap)
            feed, reused = ids[len(self.cache_ids):], len(self.cache_ids)
            logits = self.last_logits
        else:
            self.cache = self.model.make_cache()
            feed, reused, logits = ids, 0, None
        for i in range(0, len(feed), PREFILL_CHUNK):
            logits = self.model(np.array([feed[i: i + PREFILL_CHUNK]]), self.cache)[0, -1].astype(mx.float32)
            mx.eval(logits)
        self.snap = self.Q.snapshot(self.cache)
        self.cache_ids, self.last_logits = list(ids), logits
        return logits, reused

    def reset(self):
        self.cache, self.cache_ids, self.snap, self.last_logits = None, [], None, None

    # ------------------------------------------------------------------ sampling
    def _pick(self, logits, temperature, top_p, top_k):
        mx = self.mx
        if temperature <= 0:
            return int(mx.argmax(logits).item())
        lg = logits / temperature
        if top_k and top_k > 0:
            kth = mx.sort(lg)[-top_k]
            lg = mx.where(lg < kth, -float("inf"), lg)
        if 0 < top_p < 1:
            order = mx.argsort(-lg)
            sl = lg[order]
            p = mx.softmax(sl)
            keep = (mx.cumsum(p) - p) < top_p
            sl = mx.where(keep, sl, -float("inf"))
            return int(order[mx.random.categorical(sl)].item())
        return int(mx.random.categorical(lg).item())

    # ------------------------------------------------------------------ generation
    def generate(self, messages, *, effort=None, tools=None, max_tokens=4096, temperature=None, top_p=None, top_k=None,
                 seed=None, stop=None, cancel=None, cartridges=None):
        """Yield ("reasoning", text), ("content", text), ("tool_calls", calls), ("warning", text) and finally
        ("done", stats). Text events carry only the new piece. cartridges, when given, is the set to use for this
        request (swapped in without reloading); None keeps the current set."""
        if cartridges is not None:
            self.set_cartridges(cartridges)
        effort = effort_from(effort, self.default_effort)
        msgs = normalize_messages(messages)
        tools = normalize_tools(tools)
        ids = self.render(msgs, effort, tools)
        if len(ids) + max_tokens > EXACT_CONTEXT:
            yield ("warning", f"prompt {len(ids)} tokens + up to {max_tokens} new: beyond {EXACT_CONTEXT} tokens this "
                              "runner's dense attention differs from the model's own sparse attention")
        temperature = self.sampling["temperature"] if temperature is None else float(temperature)
        top_p = self.sampling["top_p"] if top_p is None else float(top_p)
        top_k = self.sampling["top_k"] if top_k is None else int(top_k)
        if seed is not None:
            self.mx.random.seed(int(seed))
        stops = [stop] if isinstance(stop, str) else [s for s in (stop or []) if s]
        t0 = time.perf_counter()
        logits, reused = self._prefill(ids)
        t1 = time.perf_counter()
        phase = "reasoning" if effort != "off" else "content"
        parts = {"reasoning": [], "content": [], "tool": []}
        shown = {"reasoning": "", "content": ""}
        calls, finish, n_new = [], "length", 0
        mx, np = self.mx, __import__("numpy")
        lead = None  # characters of leading whitespace dropped from the answer (the template trims it too)

        def emit(kind, final=False):
            nonlocal lead
            text = self.tok.decode(parts[kind])
            if not final and text.endswith("\ufffd"):
                return None
            if kind == "content":
                if lead is None:
                    if not text.strip():
                        return None
                    lead = len(text) - len(text.lstrip())
                text = text[lead:]
            new = text[len(shown[kind]):]
            shown[kind] = text
            return new or None

        stopped_by_string = False
        while n_new < max_tokens:
            if cancel is not None and cancel.is_set():
                finish = "cancelled"
                break
            t = self._pick(logits, temperature, top_p, top_k)
            n_new += 1
            if t in EOS:
                finish = "stop"
                break
            if phase == "reasoning" and t == THINK_END:
                phase = "content"
            elif t == TOOL_START:
                phase = "tool"
                parts["tool"] = []
            elif phase == "tool" and t == TOOL_END:
                found = parse_tool_call(self.tok.decode(parts["tool"], skip_special_tokens=False))
                calls.extend(found)
                phase = "content"
            elif phase == "tool":
                parts["tool"].append(t)
            else:
                parts[phase].append(t)
                piece = emit(phase)
                if piece:
                    if phase == "content" and stops:
                        full = shown["content"]
                        cut = min((full.find(s) for s in stops if s in full), default=-1)
                        if cut >= 0:
                            keep = full[:cut]
                            piece = keep[len(full) - len(piece):] if len(keep) > len(full) - len(piece) else ""
                            shown["content"] = keep
                            if piece:
                                yield ("content", piece)
                            finish, stopped_by_string = "stop", True
                            break
                    yield (phase, piece)
            logits = self.model(np.array([[t]]), self.cache)[0, -1].astype(mx.float32)
        if not stopped_by_string:
            for kind in ("reasoning", "content"):
                if parts[kind]:
                    piece = emit(kind, final=True)
                    if piece:
                        yield (kind, piece)
        if calls:
            finish = "tool_calls"
            yield ("tool_calls", calls)
        t2 = time.perf_counter()
        yield ("done", {"finish_reason": finish, "prompt_tokens": len(ids), "reused_tokens": reused,
                        "completion_tokens": n_new, "prefill_s": round(t1 - t0, 3),
                        "decode_s": round(t2 - t1, 3), "decode_tok_s": round(max(n_new - 1, 0) / max(t2 - t1, 1e-9), 2),
                        "effort": effort, "cartridges": self.plates.label()})
