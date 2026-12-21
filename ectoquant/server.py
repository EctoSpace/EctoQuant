"""ectoquant serve: a local server for Qwen4-35B-A3B (or Qwen3.5-9B on the native runner: Metal on macOS, CUDA on Windows and Linux) that speaks the OpenAI API (/v1/chat/completions, /v1/models)
and the Ollama API (/api/chat, /api/generate, /api/tags, /api/show, /api/version).

Cartridges (.ecpl, models/cartridges/): the server starts with the set given by --ecpl or --folder, else with the set
the engine loaded when it opened (none by default). A request can choose its own set, swapped in without reloading the
model: a "cartridges" field ("a + b", a list of names, or "base"), a "folder" field (that folder's .ectoquant file,
else the cartridges made for its git repository), or a model name with a tag, MODEL:a+b (for clients that only let you
pick a model). A request that names none gets the server's set. GET /v1/cartridges lists the cartridges made for this
model.

The model lives on one worker thread; HTTP threads hand requests to it through a queue, one at a time. A client
that disconnects stops its generation.
"""

from __future__ import annotations

import json
import queue
import re
import sys
import threading
import time
import uuid
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from . import __version__
from . import cartridges as CT
from .engine import EXACT_CONTEXT, MODEL_ID
from .models import model_id

MAX_BODY_BYTES = 16 * 1024 * 1024
BARE_NAME_RE = re.compile(r"^[A-Za-z0-9._-]+$")
LOOPBACK_HOSTS = {"127.0.0.1", "localhost", "::1", "[::1]"}
QWEN4_INFO = {"family": "qwen4", "parameter_size": "35B", "quantization_level": "Q4", "context_length": EXACT_CONTEXT}
STATE = {"model_id": MODEL_ID, "engine": None, "error": None, "jobs": queue.Queue(), "effort": "off", "max_tokens": 4096,
         "ready": threading.Event(), "cartridges": [], "host": "127.0.0.1", "cors_origins": (),
         "allow_request_folders": False}


def log(msg):
    print(f"[ectoquant] {msg}", file=sys.stderr, flush=True)


def _validate_http_cartridge_name(raw: str) -> str:
    name = raw.strip()
    if not name or ".." in name or name.endswith(".ecpl") or not BARE_NAME_RE.match(name):
        raise ValueError("over HTTP, cartridges must be bare library names (letters, digits, '.', '_', '-'), not file paths")
    return name


def cartridge_request(b, *, allow_folders: bool | None = None) -> dict:
    """The cartridge choice of an HTTP request body: {"cartridge_spec": ..., "folder": ...}, empty when it makes none.
    Over HTTP only bare library names are accepted (no file paths), and "folder" requires --allow-request-folders."""
    out = {}
    spec = b.get("cartridges")
    model = b.get("model")
    if spec is None and isinstance(model, str) and ":" in model:
        name, tag = (x.strip() for x in model.split(":", 1))
        if name == STATE["model_id"] and tag and tag != "latest":
            spec = tag
    if spec is not None:
        if isinstance(spec, str):
            parts = [p.strip() for p in spec.split("+") if p.strip()]
            if parts == ["base"] or not parts:
                out["cartridge_spec"] = "base"
            else:
                out["cartridge_spec"] = [_validate_http_cartridge_name(p) for p in parts]
        elif isinstance(spec, list):
            cleaned = []
            for item in spec:
                if not isinstance(item, str):
                    raise ValueError('"cartridges" list entries must be strings')
                if item.strip() == "base":
                    continue
                cleaned.append(_validate_http_cartridge_name(item))
            out["cartridge_spec"] = cleaned if cleaned else "base"
        else:
            raise ValueError('"cartridges" must be a string like "a + b" or a list of names')
    if b.get("folder") is not None:
        allow = STATE.get("allow_request_folders", False) if allow_folders is None else allow_folders
        if not allow:
            raise ValueError('"folder" is disabled over HTTP; pass --folder at startup or --allow-request-folders to opt in')
        out["folder"] = str(b["folder"])
    return out


def worker(model_path, effort, ecpl=(), folder=None):
    eng = None
    try:
        from .backend import open_engine

        eng = open_engine(model_path, default_effort=effort, log=log)
        if ecpl or folder is not None:
            STATE["cartridges"] = CT.find(eng, " + ".join(ecpl) if ecpl else None, folder)
            CT.apply(eng, STATE["cartridges"])
        else:
            STATE["cartridges"] = [Path(p) for p in CT.current(eng)]
        log(f"cartridges: {CT.label(eng)}")
        STATE["engine"] = eng
    except Exception as e:  # noqa: BLE001 - reported to every client and on the console
        STATE["error"] = f"{type(e).__name__}: {e}"
        log(f"could not load the model: {STATE['error']}")
        if eng is not None and hasattr(eng, "close"):
            eng.close()  # free the GPU now, not during interpreter shutdown after the runtime is gone
        STATE["ready"].set()
        return
    STATE["ready"].set()
    eng = STATE["engine"]
    while True:
        params, out, cancel = STATE["jobs"].get()
        try:
            spec, folder = params.pop("cartridge_spec", None), params.pop("folder", None)
            if spec is None and folder is None:
                params["cartridges"] = STATE["cartridges"]
            else:
                params["cartridges"] = CT.find(eng, spec, folder)
            for ev in CT.generate(eng, cancel=cancel, **params):
                if ev[0] == "warning":
                    log(ev[1])
                out.put(ev)
        except ValueError as e:
            out.put(("error", CT.public_message(e)))
        except Exception as e:  # noqa: BLE001
            log(f"generation failed: {type(e).__name__}: {e}")
            eng.reset()
            out.put(("error", CT.public_message(f"{type(e).__name__}: {e}")))
        out.put(None)


def now_iso():
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    server_version = "ectoquant"

    def log_message(self, fmt, *args):
        log(f"{self.command} {self.path} {args[1] if len(args) > 1 else ''}")

    # ------------------------------------------------------------------ plumbing
    def _allowed_origin(self) -> str | None:
        origin = self.headers.get("Origin")
        if not origin:
            return None
        allowed = STATE.get("cors_origins") or ()
        if "*" in allowed:
            return "*"
        if origin in allowed:
            return origin
        return None

    def _check_access(self, ollama=False) -> bool:
        """Protect against DNS rebinding (Host allow-list) and cross-origin browser requests (no CORS by default)."""
        host_hdr = (self.headers.get("Host") or "").strip()
        if host_hdr:
            if host_hdr.startswith("["):
                host_only = host_hdr.split("]", 1)[0] + "]"
            else:
                host_only = host_hdr.split(":", 1)[0]
            allowed_hosts = LOOPBACK_HOSTS | {str(STATE.get("host") or "127.0.0.1")}
            if host_only.lower() not in {h.lower() for h in allowed_hosts}:
                self._error("forbidden Host header", 403, ollama)
                return False
        origin = self.headers.get("Origin")
        if origin and self._allowed_origin() is None:
            self._error("cross-origin request refused; pass --cors-origin to allow browser origins", 403, ollama)
            return False
        return True

    def _cors(self):
        origin = self._allowed_origin()
        if origin:
            self.send_header("Access-Control-Allow-Origin", origin)
            self.send_header("Vary", "Origin")
            self.send_header("Access-Control-Allow-Headers", "Content-Type, Authorization")
            self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")

    def _json(self, obj, code=200):
        body = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self._cors()
        self.end_headers()
        self.wfile.write(body)

    def _text(self, text, code=200):
        body = text.encode()
        self.send_response(code)
        self.send_header("Content-Type", "text/plain; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self._cors()
        self.end_headers()
        self.wfile.write(body)

    def _start_stream(self, ctype):
        self.send_response(200)
        self.send_header("Content-Type", ctype)
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Transfer-Encoding", "chunked")
        self._cors()
        self.end_headers()

    def _chunk(self, data: bytes):
        self.wfile.write(b"%x\r\n%s\r\n" % (len(data), data))
        self.wfile.flush()

    def _end_stream(self):
        self.wfile.write(b"0\r\n\r\n")
        self.wfile.flush()

    def _body(self):
        raw_len = self.headers.get("Content-Length")
        try:
            n = int(raw_len or 0)
        except ValueError:
            return ("invalid Content-Length header", 400)
        if n < 0:
            return ("negative Content-Length header", 400)
        if n > MAX_BODY_BYTES:
            return (f"request body exceeds {MAX_BODY_BYTES // (1024 * 1024)} MiB limit", 413)
        raw = self.rfile.read(n) if n else b"{}"
        try:
            obj = json.loads(raw or b"{}")
        except json.JSONDecodeError:
            return ("request body must be valid JSON", 400)
        if not isinstance(obj, dict):
            return ("request body must be a JSON object", 400)
        return obj

    def _error(self, msg, code=400, ollama=False):
        if ollama:
            self._json({"error": msg}, code)
        else:
            self._json({"error": {"message": msg, "type": "invalid_request_error" if code < 500 else "server_error"}}, code)

    def _engine_ready(self, ollama):
        STATE["ready"].wait()
        if STATE["error"]:
            self._error(f"model not loaded: {CT.public_message(STATE['error'])}", 503, ollama)
            return False
        return True

    def _run(self, params):
        """Queue a job; yield its events until it ends. Sets the cancel flag if the caller stops reading."""
        out, cancel = queue.Queue(), threading.Event()
        STATE["jobs"].put((params, out, cancel))
        try:
            while True:
                ev = out.get()
                if ev is None:
                    return
                yield ev
        finally:
            cancel.set()

    # ------------------------------------------------------------------ routes
    def do_OPTIONS(self):
        if not self._check_access(self.path.startswith("/api/")):
            return
        self.send_response(204)
        self._cors()
        self.send_header("Content-Length", "0")
        self.end_headers()

    def do_HEAD(self):
        if not self._check_access(self.path.startswith("/api/")):
            return
        self.send_response(200)
        self._cors()
        self.send_header("Content-Length", "0")
        self.end_headers()

    def do_GET(self):
        path = self.path.split("?")[0].rstrip("/") or "/"
        if not self._check_access(path.startswith("/api/")):
            return
        if path == "/":
            return self._text(f"Ollama is running (EctoQuant v{__version__} server for {getattr(STATE['engine'], 'name', 'Qwen4-35B-A3B')})")
        if path == "/api/version":
            return self._json({"version": "0.12.0", "ectoquant_version": __version__})
        if path in ("/v1/models", "/models"):
            return self._json({"object": "list", "data": [{"id": STATE["model_id"], "object": "model", "created": int(time.time()), "owned_by": "ectoquant"}]})
        if path.startswith("/v1/models/"):
            return self._json({"id": STATE["model_id"], "object": "model", "created": int(time.time()), "owned_by": "ectoquant"})
        if path == "/api/tags":
            return self._json({"models": [self._ollama_model()]})
        if path == "/api/ps":
            return self._json({"models": [self._ollama_model()] if STATE["engine"] else []})
        if path in ("/v1/cartridges", "/cartridges"):
            eng = STATE["engine"]
            if eng is None:
                return self._error("the model is still loading", 503)
            return self._json({"active": CT.label(eng), "server_default": " + ".join(Path(p).stem for p in STATE["cartridges"]) or "base",
                               "data": [{"id": n, "file": p.name, "repo": m.get("repo"), "kind": m.get("kind"),
                                         "model": f"{STATE['model_id']}:{n}"} for n, p, m in CT.library(eng)]})
        if path == "/health":
            return self._json({"status": "ok" if STATE["engine"] else ("error" if STATE["error"] else "loading"),
                               "version": __version__})
        return self._error(f"unknown path {path}", 404)

    def do_POST(self):
        path = self.path.split("?")[0].rstrip("/")
        ollama = path.startswith("/api/")
        if not self._check_access(ollama):
            return
        body = self._body()
        if isinstance(body, tuple):
            return self._error(body[0], body[1], ollama)
        try:
            cartridge_request(body)
        except ValueError as e:
            return self._error(str(e), 400, ollama)
        try:
            if path in ("/v1/chat/completions", "/chat/completions"):
                return self._openai_chat(body)
            if path == "/api/chat":
                return self._ollama_chat(body)
            if path == "/api/generate":
                return self._ollama_generate(body)
            if path == "/api/show":
                return self._json(self._ollama_show())
        except ValueError as e:
            return self._error(CT.public_message(e), 400, ollama)
        except (BrokenPipeError, ConnectionResetError):
            log("client disconnected; its generation was stopped")
            return
        return self._error(f"unknown path {path}", 404, ollama)

    # ------------------------------------------------------------------ OpenAI
    @staticmethod
    def _pos_int(val, name: str, default: int) -> int:
        if val is None:
            return default
        if isinstance(val, bool) or not isinstance(val, (int, float, str)):
            raise ValueError(f"{name} must be a positive integer")
        n = int(val)
        if n <= 0:
            raise ValueError(f"{name} must be at least 1")
        return n

    @staticmethod
    def _opt_float(val, name: str, lo: float | None = None, hi: float | None = None):
        if val is None:
            return None
        if isinstance(val, bool) or not isinstance(val, (int, float, str)):
            raise ValueError(f"{name} must be a number")
        v = float(val)
        if lo is not None and v < lo:
            raise ValueError(f"{name} must be >= {lo}")
        if hi is not None and v > hi:
            raise ValueError(f"{name} must be <= {hi}")
        return v

    @staticmethod
    def _opt_int(val, name: str, lo: int | None = None):
        if val is None:
            return None
        if isinstance(val, bool) or not isinstance(val, (int, float, str)):
            raise ValueError(f"{name} must be an integer")
        v = int(val)
        if lo is not None and v < lo:
            raise ValueError(f"{name} must be >= {lo}")
        return v

    def _openai_params(self, b):
        effort = b.get("reasoning_effort")
        if effort is None and isinstance(b.get("reasoning"), dict):
            effort = b["reasoning"].get("effort")
        raw_max = b.get("max_completion_tokens") if b.get("max_completion_tokens") is not None else b.get("max_tokens")
        p = {"messages": b.get("messages"), "tools": b.get("tools"),
             "max_tokens": self._pos_int(raw_max, "max_tokens", STATE["max_tokens"]),
             "temperature": self._opt_float(b.get("temperature"), "temperature", 0.0, 10.0),
             "top_p": self._opt_float(b.get("top_p"), "top_p", 0.0, 1.0),
             "seed": self._opt_int(b.get("seed"), "seed"), "stop": b.get("stop"),
             "effort": effort, **cartridge_request(b)}
        if b.get("tool_choice") == "none":
            p["tools"] = None
        return p

    def _openai_chat(self, b):
        if not self._engine_ready(False):
            return
        if b.get("n", 1) not in (1, None):
            return self._error("only n=1 is supported")
        params = self._openai_params(b)
        cid, created = "chatcmpl-" + uuid.uuid4().hex[:24], int(time.time())
        stream = bool(b.get("stream"))
        so = b.get("stream_options")
        include_usage = bool(so.get("include_usage")) if isinstance(so, dict) else False

        def chunk(delta, finish=None, usage=None):
            c = {"id": cid, "object": "chat.completion.chunk", "created": created, "model": STATE["model_id"],
                 "choices": [{"index": 0, "delta": delta, "finish_reason": finish}]}
            if usage is not None:
                c["choices"], c["usage"] = [], usage
            return b"data: " + json.dumps(c).encode() + b"\n\n"

        content, reasoning, calls, done = [], [], [], None
        if stream:
            first = True
            for kind, val in self._run(params):
                if first:
                    if kind == "error":
                        return self._error(val)
                    self._start_stream("text/event-stream")
                    self._chunk(chunk({"role": "assistant", "content": ""}))
                    first = False
                if kind == "content":
                    self._chunk(chunk({"content": val}))
                elif kind == "reasoning":
                    self._chunk(chunk({"reasoning_content": val}))
                elif kind == "tool_calls":
                    tc = [{"index": i, "id": "call_" + uuid.uuid4().hex[:24], "type": "function",
                           "function": {"name": c["name"], "arguments": json.dumps(c["arguments"])}} for i, c in enumerate(val)]
                    self._chunk(chunk({"tool_calls": tc}))
                elif kind == "error":
                    self._chunk(b"data: " + json.dumps({"error": {"message": val}}).encode() + b"\n\n")
                elif kind == "done":
                    done = val
            if first:
                return self._error("generation ended without output", 500)
            if done:
                self._chunk(chunk({}, self._finish(done)))
                if include_usage:
                    self._chunk(chunk({}, usage=self._usage(done)))
            self._chunk(b"data: [DONE]\n\n")
            return self._end_stream()
        for kind, val in self._run(params):
            if kind == "content":
                content.append(val)
            elif kind == "reasoning":
                reasoning.append(val)
            elif kind == "tool_calls":
                calls.extend(val)
            elif kind == "error":
                return self._error(val)
            elif kind == "done":
                done = val
        msg = {"role": "assistant", "content": "".join(content)}
        if reasoning:
            msg["reasoning_content"] = "".join(reasoning)
        if calls:
            msg["tool_calls"] = [{"id": "call_" + uuid.uuid4().hex[:24], "type": "function",
                                  "function": {"name": c["name"], "arguments": json.dumps(c["arguments"])}} for c in calls]
        self._json({"id": cid, "object": "chat.completion", "created": created, "model": STATE["model_id"],
                    "choices": [{"index": 0, "message": msg, "finish_reason": self._finish(done)}],
                    "usage": self._usage(done)})

    @staticmethod
    def _finish(done):
        f = (done or {}).get("finish_reason", "stop")
        return {"cancelled": "stop"}.get(f, f)

    @staticmethod
    def _usage(done):
        d = done or {}
        return {"prompt_tokens": d.get("prompt_tokens", 0), "completion_tokens": d.get("completion_tokens", 0),
                "total_tokens": d.get("prompt_tokens", 0) + d.get("completion_tokens", 0),
                "prompt_tokens_details": {"cached_tokens": d.get("reused_tokens", 0)}}

    # ------------------------------------------------------------------ Ollama
    def _ollama_model(self):
        size = STATE["engine"].model_bytes if STATE["engine"] else 0
        info = getattr(STATE["engine"], "info", QWEN4_INFO)
        return {"name": STATE["model_id"] + ":latest", "model": STATE["model_id"] + ":latest", "modified_at": now_iso(), "size": size,
                "digest": "", "details": {"parent_model": "", "format": "ecqf", "family": info["family"], "families": [info["family"]],
                                          "parameter_size": info["parameter_size"], "quantization_level": info["quantization_level"]}}

    def _ollama_show(self):
        return {"modelfile": "", "parameters": "", "template": "", "details": self._ollama_model()["details"],
                "model_info": self._model_info(),
                "capabilities": ["completion", "tools", "thinking"]}

    def _model_info(self):
        info = getattr(STATE["engine"], "info", QWEN4_INFO)
        return {"general.architecture": info["family"], f"{info['family']}.context_length": info["context_length"]}

    def _ollama_params(self, b):
        o = b.get("options")
        if o is not None and not isinstance(o, dict):
            raise ValueError('"options" must be a JSON object')
        o = o or {}
        raw_n = o.get("num_predict")
        n = self._opt_int(raw_n, "num_predict") if raw_n is not None else 0
        return {"messages": b.get("messages"), "tools": b.get("tools"), "max_tokens": n if n and n > 0 else STATE["max_tokens"],
                "temperature": self._opt_float(o.get("temperature"), "temperature", 0.0, 10.0),
                "top_p": self._opt_float(o.get("top_p"), "top_p", 0.0, 1.0),
                "top_k": self._opt_int(o.get("top_k"), "top_k", 0),
                "seed": self._opt_int(o.get("seed"), "seed"),
                "stop": o.get("stop"), "effort": b.get("think"), **cartridge_request(b)}

    def _ollama_stream(self, params, make):
        """Run a job and write Ollama NDJSON (stream) or one JSON object. make(kind, val) builds the message part."""
        stream = params.pop("stream")
        t0 = time.perf_counter()
        acc = {"content": [], "thinking": [], "tool_calls": []}
        first, done = True, None
        for kind, val in self._run(params):
            if kind == "error":
                if first:
                    return self._error(val, 400, True)
                self._chunk(json.dumps({"error": val}).encode() + b"\n")
                break
            if kind == "done":
                done = val
                continue
            if kind == "warning":
                continue
            if kind == "tool_calls":
                acc["tool_calls"].extend({"function": {"name": c["name"], "arguments": c["arguments"]}} for c in val)
            else:
                acc["content" if kind == "content" else "thinking"].append(val)
            if stream:
                if first:
                    self._start_stream("application/x-ndjson")
                    first = False
                self._chunk(json.dumps({"model": STATE["model_id"], "created_at": now_iso(), **make(kind, val), "done": False}).encode() + b"\n")
        d = done or {}
        final = {"model": STATE["model_id"], "created_at": now_iso(), "done": True,
                 "done_reason": {"length": "length"}.get(d.get("finish_reason"), "stop"),
                 "total_duration": int((time.perf_counter() - t0) * 1e9), "load_duration": 0,
                 "prompt_eval_count": d.get("prompt_tokens", 0), "prompt_eval_duration": int(d.get("prefill_s", 0) * 1e9),
                 "eval_count": d.get("completion_tokens", 0), "eval_duration": int(d.get("decode_s", 0) * 1e9)}
        if stream:
            if first:
                self._start_stream("application/x-ndjson")
            final.update(make("final", None))
            self._chunk(json.dumps(final).encode() + b"\n")
            return self._end_stream()
        final.update(make("all", acc))
        self._json(final)

    def _ollama_chat(self, b):
        if not self._engine_ready(True):
            return
        params = self._ollama_params(b)
        params["stream"] = b.get("stream", True) is not False

        def make(kind, val):
            if kind == "all":
                m = {"role": "assistant", "content": "".join(val["content"])}
                if val["thinking"]:
                    m["thinking"] = "".join(val["thinking"])
                if val["tool_calls"]:
                    m["tool_calls"] = val["tool_calls"]
                return {"message": m}
            if kind == "final":
                return {"message": {"role": "assistant", "content": ""}}
            if kind == "tool_calls":
                return {"message": {"role": "assistant", "content": "", "tool_calls": [{"function": {"name": c["name"], "arguments": c["arguments"]}} for c in val]}}
            if kind == "reasoning":
                return {"message": {"role": "assistant", "content": "", "thinking": val}}
            return {"message": {"role": "assistant", "content": val}}

        self._ollama_stream(params, make)

    def _ollama_generate(self, b):
        if not self._engine_ready(True):
            return
        if not b.get("prompt") and not b.get("messages"):
            return self._json({"model": STATE["model_id"], "created_at": now_iso(), "response": "", "done": True, "done_reason": "load"})
        msgs = ([{"role": "system", "content": b["system"]}] if b.get("system") else []) + [{"role": "user", "content": b.get("prompt", "")}]
        params = self._ollama_params({**b, "messages": msgs})
        params["stream"] = b.get("stream", True) is not False

        def make(kind, val):
            if kind == "all":
                r = {"response": "".join(val["content"])}
                if val["thinking"]:
                    r["thinking"] = "".join(val["thinking"])
                return r
            if kind == "final":
                return {"response": ""}
            if kind == "reasoning":
                return {"response": "", "thinking": val}
            return {"response": val if kind == "content" else ""}

        self._ollama_stream(params, make)


class Server(ThreadingHTTPServer):
    daemon_threads = True

    def handle_error(self, request, client_address):
        err = sys.exc_info()[1]
        if isinstance(err, (BrokenPipeError, ConnectionResetError, TimeoutError)):
            return  # the client went away; nothing to answer
        log(f"request from {client_address[0]} failed: {type(err).__name__}: {err}")


def run(model_path, host="127.0.0.1", port=11434, effort="off", max_tokens=4096, ecpl=(), folder=None,
        cors_origins=(), allow_request_folders=False, allow_lan=False):
    if host not in LOOPBACK_HOSTS:
        if not allow_lan:
            print(f"Refusing to bind non-loopback address {host} without --allow-lan "
                  "(ectoquant serve has no authentication).", file=sys.stderr)
            return 1
        print(f"WARNING: listening on {host}:{port} with no authentication. Anyone on that network can run the model.",
              file=sys.stderr, flush=True)
    STATE["effort"], STATE["max_tokens"] = effort, max_tokens
    STATE["host"] = host
    STATE["cors_origins"] = tuple(cors_origins or ())
    STATE["allow_request_folders"] = bool(allow_request_folders)
    STATE["model_id"] = model_id(Path(model_path))
    try:
        httpd = Server((host, port), Handler)
    except OSError as e:
        print(f"Cannot listen on {host}:{port} ({e.strerror}). Is Ollama or another server using it? "
              f"Stop it, or pick another port: uv run ectoquant serve --port {port + 1}", file=sys.stderr)
        return 1
    base = f"http://{host}:{port}"
    log(f"loading the model; meanwhile {base}/health says loading. OpenAI API: {base}/v1, Ollama API: {base}")
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    worker_thread = threading.Thread(target=worker, args=(model_path, effort, list(ecpl or ()), folder), daemon=True)
    worker_thread.start()
    STATE["ready"].wait()
    if STATE["error"]:
        httpd.shutdown()
        return 1
    log(f"ready: model name {STATE['model_id']}, thinking {effort} by default, Ctrl+C to stop")
    try:
        while worker_thread.is_alive():
            worker_thread.join(1.0)
    except KeyboardInterrupt:
        pass
    finally:
        httpd.shutdown()
        httpd.server_close()
    return 0
