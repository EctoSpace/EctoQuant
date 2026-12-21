"""Qwen3.5 chat engine on the native runners, through the C ABI of native/src/ectoquant.h: on Windows the CUDA
runner, native/cuda/build/ectoquant.dll; on macOS the Metal runner, native/build/libectoquant.dylib (make -C native).
Both read the same .ecqf file.

The library holds the model and samples on the C side; this file renders the chat template, tokenizes and decodes, and
speaks the same event protocol as engine.Engine, so ectoquant chat and ectoquant serve use either one.

Conversation cache: the model state is recurrent (DeltaNet layers) and cannot be rolled back, so the engine keeps
the exact ids it has read, prompt and generated. When the next prompt starts with exactly those ids it reads only
the rest; any other prompt is read from the start.

Settings from the environment: ECTOQUANT_CUDA_DLL (another runner library) and ECTOQUANT_CUDA_CTX (the context,
default 32768 tokens; the fp16 cache takes about 32 KiB per token). Cartridges are stacked in order on the base model,
which they never change; ectoquant chat and serve choose them (--ecpl, --folder, ectoquant/cartridges.py), and
ECTOQUANT_CARTRIDGES only adds folders to search for them by name, as for every engine.
"""

from __future__ import annotations

import ctypes
import json
import os
import re
import sys
import time
from pathlib import Path

from .engine import THINK_END, TOOL_END, TOOL_START, effort_from, normalize_messages, normalize_tools, parse_tool_call

ROOT = Path(__file__).resolve().parents[1]
MAC = sys.platform == "darwin"
LINUX = sys.platform.startswith("linux")
DLL_PATH = (ROOT / "native" / "build" / "libectoquant.dylib" if MAC
            else ROOT / "native" / "cuda" / "build" / ("libectoquant.so" if LINUX else "ectoquant.dll"))
RUNNER = "Metal runner" if MAC else "CUDA runner"
BUILD_HINT = "make -C native" if MAC else ("bash native/cuda/build.sh" if LINUX else "native\\cuda\\build.bat")
DEFAULT_CTX = 32768
RUNS = ("qwen3_5",)  # config.json model_type values this engine runs (Qwen3.5-9B and Qwen3.8-27B)


def dll_path() -> Path:
    return Path(os.environ["ECTOQUANT_CUDA_DLL"]) if os.environ.get("ECTOQUANT_CUDA_DLL") else DLL_PATH


def side_folder(model_path: Path) -> Path:
    """Where the tokenizer, chat template and config of a model are: its .sidecars folder, a matching sidecars/<stem>
    folder (Qwen3.8-27B), or the model's own folder."""
    from .models import side_of

    side = side_of(model_path)
    return side if side.is_dir() else model_path.parent


def _default_ctx(model_path: Path) -> int:
    if MAC and model_path.stat().st_size > 10 * (1024 ** 3):
        from .doctor import _ram_bytes

        ram_gib = _ram_bytes("Darwin") / (1024 ** 3)
        if 0 < ram_gib < 36:
            return 8192
    return DEFAULT_CTX


def load_template(side: Path):
    """The model's chat template, in a jinja2 environment set up as transformers sets up apply_chat_template."""
    import jinja2
    import jinja2.ext

    class Generation(jinja2.ext.Extension):
        """{% generation %}...{% endgeneration %} (the Qwen3.8-27B template): transformers uses it to mark assistant
        tokens for training masks and renders the body unchanged in its own call block, so this does the same."""

        tags = {"generation"}

        def parse(self, parser):
            lineno = next(parser.stream).lineno
            body = parser.parse_statements(("name:endgeneration",), drop_needle=True)
            return jinja2.nodes.CallBlock(self.call_method("_body"), [], [], body).set_lineno(lineno)

        def _body(self, caller):
            return caller()

    env = jinja2.Environment(trim_blocks=True, lstrip_blocks=True, extensions=["jinja2.ext.loopcontrols", Generation])

    def raise_exception(msg):
        raise ValueError(msg)

    def tojson(x, ensure_ascii=False, indent=None, separators=None, sort_keys=False):
        return json.dumps(x, ensure_ascii=ensure_ascii, indent=indent, separators=separators, sort_keys=sort_keys)

    env.globals["raise_exception"] = raise_exception
    env.filters["tojson"] = tojson
    return env.from_string((side / "chat_template.jinja").read_text(encoding="utf-8"))


def render_ids(template, tok, messages, effort, tools=None) -> list[int]:
    s = template.render(messages=messages, tools=tools, add_generation_prompt=True, enable_thinking=effort != "off")
    return tok.encode(s, add_special_tokens=False).ids


def _bind(lib):
    L, D, P, I = ctypes.c_long, ctypes.c_double, ctypes.c_char_p, ctypes.POINTER(ctypes.c_int)
    sig = {
        "ecq_open": ([P, P, P, L], L), "ecq_close": ([L], L), "ecq_last_error": ([], P),
        "ecq_add_cartridge": ([L, P], L), "ecq_clear_cartridges": ([L], L), "ecq_cartridge_count": ([L], L),
        "ecq_reset": ([L], L), "ecq_prefill": ([L, I, L], L), "ecq_set_sampling": ([L, D, D, L, L], L),
        "ecq_sample": ([L], L), "ecq_step": ([L, L], L), "ecq_position": ([L], L), "ecq_max_ctx": ([L], L),
        "ecq_is_stop": ([L, L], L), "ecq_last_peak_rss_gib": ([L], D),
    }
    for name, (args, res) in sig.items():
        fn = getattr(lib, name)
        fn.argtypes, fn.restype = args, res
    return lib


class CudaEngine:
    def __init__(self, model_path, default_effort: str = "off", log=print, max_ctx=None, cartridges=None):
        model_path = Path(model_path)
        if not model_path.is_file():
            raise FileNotFoundError(f"{model_path} not found")
        lib_file = dll_path()
        if not lib_file.is_file():
            raise FileNotFoundError(f"{lib_file} not found; build it with {BUILD_HINT}")
        from tokenizers import Tokenizer

        t0 = time.perf_counter()
        self.side = side_folder(model_path)
        cfg = json.loads((self.side / "config.json").read_text(encoding="utf-8"))
        if cfg.get("model_type") not in RUNS:
            raise ValueError(f"model type {cfg.get('model_type')}: the {RUNNER} runs {', '.join(RUNS)}")
        self.lib = _bind(ctypes.CDLL(str(lib_file)))
        ctx = int(max_ctx or os.environ.get("ECTOQUANT_CUDA_CTX") or _default_ctx(model_path))
        # The DLL checks tokenizer.json and chat_template.jinja against the hashes pinned in the model before it opens
        # it, so the files read below are the ones the model was made with.
        h = self.lib.ecq_open(str(model_path).encode(), None, str(self.side).encode(), ctx)
        if h < 0:
            raise RuntimeError(self._error())
        self.h = h
        self.tok = Tokenizer.from_file(str(self.side / "tokenizer.json"))
        self.template = load_template(self.side)
        gc_file = self.side / "generation_config.json"
        gc = json.loads(gc_file.read_text(encoding="utf-8")) if gc_file.is_file() else {}
        self.sampling = {"temperature": float(gc.get("temperature", 0.0)), "top_p": float(gc.get("top_p", 1.0)),
                         "top_k": int(gc.get("top_k", 0))}
        self.default_effort = default_effort
        self.cache_ids: list[int] = []
        self.max_ctx = int(self.lib.ecq_max_ctx(h))
        self.model_path = model_path
        self.model_bytes = model_path.stat().st_size
        self.name = model_path.name[: -len(".ecqf")]
        size = re.search(r"(\d+(?:\.\d+)?)b", self.name.lower().split("-", 1)[-1])
        self.info = {"family": cfg.get("model_type"), "parameter_size": (size.group(1) + "B") if size else "",
                     "quantization_level": "ecqf 3/4 bit", "context_length": self.max_ctx}
        self.cartridges: list[str] = []
        if cartridges:
            self.set_cartridges(cartridges)
        with open(model_path, "rb") as _fh:
            _hdr = _fh.read(96)
        self.fingerprint = _hdr[64:96].hex() if len(_hdr) >= 96 and _hdr[:4] == b"ECQF" else ""
        self.log = log
        self.load_s = time.perf_counter() - t0
        kv_note = ""
        if not MAC:
            kv_note = ", kv f32 (--kv-f32)" if os.environ.get("ECTOQUANT_KV_F32") == "1" else ", kv fp16"
        log(f"loaded {model_path.name} in {self.load_s:.1f} s on the {RUNNER} "
            f"(fingerprint {self.fingerprint or 'unknown'}, {self.max_ctx} token context{kv_note}"
            + (f", cartridges {', '.join(Path(p).name for p in self.cartridges)}" if self.cartridges else "") + ")")
        if not gc_file.is_file():
            log("no generation_config.json next to the model: greedy unless a request sets a temperature")
        log("thinking: this model's template has one switch, so low, high and xhigh all turn it on")

    # ------------------------------------------------------------------ plumbing
    def _error(self) -> str:
        msg = self.lib.ecq_last_error()
        return msg.decode("utf-8", "replace") if msg else f"unknown error in {dll_path().name}"

    def _check(self, rc):
        if rc < 0:
            raise RuntimeError(self._error())
        return rc

    def close(self):
        if getattr(self, "h", None) is not None:
            self.lib.ecq_close(self.h)
            self.h = None

    def __del__(self):
        try:
            self.close()
        except Exception:  # noqa: BLE001 - interpreter shutdown
            pass

    def set_cartridges(self, paths):
        """Stack .ecpl cartridges in order (the first applied first), replacing any applied before. A refused one
        leaves the stack as it was and raises. The conversation cache starts over."""
        self.cache_ids = []
        self._check(self.lib.ecq_clear_cartridges(self.h))
        self.cartridges = []
        for p in paths:
            if self.lib.ecq_add_cartridge(self.h, str(p).encode()) < 0:
                err = self._error()
                self._check(self.lib.ecq_clear_cartridges(self.h))
                self.cartridges = []
                raise ValueError(f"cartridge {p} refused: {err}")
            self.cartridges.append(str(p))

    def reset(self):
        self.cache_ids = []
        self._check(self.lib.ecq_reset(self.h))

    # ------------------------------------------------------------------ prompt
    def render(self, messages, effort, tools=None) -> list[int]:
        return render_ids(self.template, self.tok, messages, effort, tools)

    def _feed(self, ids):
        arr = (ctypes.c_int * len(ids))(*ids)
        self._check(self.lib.ecq_prefill(self.h, arr, len(ids)))

    def _prefill(self, ids):
        n = len(self.cache_ids)
        if n and len(ids) >= n and ids[:n] == self.cache_ids and self.lib.ecq_position(self.h) == n:
            feed, reused = ids[n:], n
        else:
            self._check(self.lib.ecq_reset(self.h))
            self.cache_ids, feed, reused = [], ids, 0
        if feed:
            if MAC and self.model_bytes > 10 * (1024 ** 3) and len(feed) >= 2048:
                est_s = max(15, int((len(feed) / 48.0) * (1.0 + len(ids) / 8192.0)))
                self.log(f"reading {len(feed)} prompt tokens on the 27B Metal runner (expect roughly {est_s} s; "
                         "long prompts are slow because attention is not tiled yet)")
            self._feed(feed)
        self.cache_ids = list(ids)
        return reused

    def _step(self, t):
        self._check(self.lib.ecq_step(self.h, t))
        self.cache_ids.append(t)

    # ------------------------------------------------------------------ generation
    def generate(self, messages, *, effort=None, tools=None, max_tokens=4096, temperature=None, top_p=None, top_k=None,
                 seed=None, stop=None, cancel=None):
        """Yield ("reasoning", text), ("content", text), ("tool_calls", calls), ("warning", text) and finally
        ("done", stats). Text events carry only the new piece."""
        effort = effort_from(effort, self.default_effort)
        msgs = normalize_messages(messages)
        tools = normalize_tools(tools)
        ids = self.render(msgs, effort, tools)
        if len(ids) >= self.max_ctx:
            raise ValueError(f"the prompt has {len(ids)} tokens and the context holds {self.max_ctx}; "
                             "start a new conversation or set ECTOQUANT_CUDA_CTX higher")
        limit = min(int(max_tokens), self.max_ctx - len(ids))
        if limit < max_tokens:
            yield ("warning", f"prompt {len(ids)} tokens: the {self.max_ctx} token context leaves room for {limit} new")
        temperature = self.sampling["temperature"] if temperature is None else float(temperature)
        top_p = self.sampling["top_p"] if top_p is None else float(top_p)
        top_k = self.sampling["top_k"] if top_k is None else int(top_k)
        self._check(self.lib.ecq_set_sampling(self.h, temperature, top_p, top_k, -1 if seed is None else int(seed) & 0x7FFFFFFF))
        stops = [stop] if isinstance(stop, str) else [s for s in (stop or []) if s]
        t0 = time.perf_counter()
        try:
            reused = self._prefill(ids)
        except Exception:
            self.cache_ids = []
            raise
        t1 = time.perf_counter()
        phase = "reasoning" if effort != "off" else "content"
        parts = {"reasoning": [], "content": [], "tool": []}
        shown = {"reasoning": "", "content": ""}
        calls, finish, n_new = [], "length", 0
        lead = None  # characters of leading whitespace dropped from the answer (the template trims it too)

        def emit(kind, final=False):
            nonlocal lead
            text = self.tok.decode(parts[kind])
            if not final and text.endswith("�"):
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
        while n_new < limit:
            if cancel is not None and cancel.is_set():
                finish = "cancelled"
                break
            t = int(self._check(self.lib.ecq_sample(self.h)))
            n_new += 1
            if self.lib.ecq_is_stop(self.h, t) == 1:
                finish = "stop"
                break
            if phase == "reasoning" and t == THINK_END:
                phase = "content"
            elif t == TOOL_START:
                phase = "tool"
                parts["tool"] = []
            elif phase == "tool" and t == TOOL_END:
                calls.extend(parse_tool_call(self.tok.decode(parts["tool"], skip_special_tokens=False)))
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
            if n_new < limit:
                self._step(t)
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
                        "prefill_tok_s": round((len(ids) - reused) / max(t1 - t0, 1e-9), 1),
                        "decode_s": round(t2 - t1, 3), "decode_tok_s": round(max(n_new - 1, 0) / max(t2 - t1, 1e-9), 2),
                        "effort": effort})
