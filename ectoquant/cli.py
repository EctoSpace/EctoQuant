"""uv run ectoquant doctor | start | chat | serve | models"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

from . import __version__
from .engine import EFFORTS


def main(argv=None):
    p = argparse.ArgumentParser(prog="ectoquant", description="Run EctoQuant models on this computer.")
    p.add_argument("-V", "--version", action="version", version=f"EctoQuant v{__version__}")
    sub = p.add_subparsers(dest="cmd", required=True)

    d = sub.add_parser("doctor", help="what this computer can run")
    d.add_argument("--json", action="store_true")

    def model_args(sp, serve_flags=True):
        sp.add_argument("--model", default=None, help="the .ecqf file, or a folder to search (default: the model found, "
                        "or a choice when there are several)")
        sp.add_argument("--models-dir", action="append", default=[], metavar="FOLDER",
                        help="also search this folder for models (remembered for later runs)")
        sp.add_argument("--effort", choices=EFFORTS, default="off", help="thinking before answering (default off)")
        sp.add_argument("--max-tokens", type=int, default=4096, help="longest answer, in tokens")
        sp.add_argument("--ecpl", action="append", default=[], metavar="CARTRIDGE",
                        help="apply a cartridge (a name from models/cartridges/ or an .ecpl path); give it again to "
                             "stack another on top, in order")
        sp.add_argument("--folder", default=None, metavar="FOLDER",
                        help="use the cartridges chosen for this folder: its .ectoquant file, else the ones made for its "
                             "git repository")
        sp.add_argument("--recheck", action="store_true", help="hash every tensor again instead of using the cached stamp")
        sp.add_argument("--kv-f32", action="store_true", help="CUDA runner: use float32 KV cache instead of fp16")
        if serve_flags:
            sp.add_argument("--host", default="127.0.0.1", help="address to listen on (default this computer only)")
            sp.add_argument("--port", type=int, default=11434, help="port (default 11434, the Ollama port)")
            sp.add_argument("--cors-origin", action="append", default=[], metavar="ORIGIN",
                            help="allow browser CORS from this Origin (default: none; pass '*' to allow any origin)")
            sp.add_argument("--allow-request-folders", action="store_true",
                            help="allow HTTP request bodies to pass a local 'folder' path for cartridge lookup")
            sp.add_argument("--allow-lan", action="store_true",
                            help="confirm binding a non-loopback --host with no authentication")

    c = sub.add_parser("chat", help="talk with the model in the terminal (Qwen4-35B-A3B or Qwen3.5-9B)")
    model_args(c, serve_flags=False)
    c.add_argument("--system", default=None, help="a system message")
    c.add_argument("--temperature", type=float, default=None, help="0 for the same answer every time")

    s = sub.add_parser("serve", help="OpenAI and Ollama compatible local server")
    model_args(s)

    st = sub.add_parser("start", help="download, check and open the chat (or the server with --serve)")
    model_args(st)
    st.add_argument("--serve", action="store_true", help="start the server instead of the chat")
    st.add_argument("--force", action="store_true", help="try even if doctor says this computer cannot run it")
    st.add_argument("--temperature", type=float, default=None, help="chat only: 0 for the same answer every time")

    m = sub.add_parser("models", help="list the models found and where they were looked for")
    m.add_argument("--models-dir", action="append", default=[], metavar="FOLDER", help="also search this folder")
    m.add_argument("--forget", metavar="FOLDER", help="stop searching a remembered folder")

    a = p.parse_args(argv)
    if a.cmd == "models":
        from . import models

        if a.forget:
            gone = models.forget_dir(Path(a.forget))
            print(f"Forgot {a.forget}." if gone else f"{a.forget} was not a remembered folder.")
        print(models.listing(a.models_dir))
        return 0
    if a.cmd == "doctor":
        from . import doctor

        return doctor.main(as_json=a.json)
    if a.cmd == "start":
        from . import start

        if a.kv_f32:
            os.environ["ECTOQUANT_KV_F32"] = "1"
        return start.run(a.model, a.models_dir, serve=a.serve, force=a.force, recheck=a.recheck, host=a.host,
                         port=a.port, effort=a.effort, max_tokens=a.max_tokens, temperature=a.temperature,
                         ecpl=a.ecpl, folder=a.folder, cors_origins=a.cors_origin,
                         allow_request_folders=a.allow_request_folders, allow_lan=a.allow_lan)
    model, code = pick(a)
    if model is None:
        return code
    if a.kv_f32:
        os.environ["ECTOQUANT_KV_F32"] = "1"
    from . import start as ST

    if not ST.verify(model, force=a.recheck):
        return 1
    if a.cmd == "chat":
        from . import chat
        from .backend import open_engine

        try:
            eng = open_engine(model, default_effort=a.effort)
        except (OSError, ImportError, RuntimeError, ValueError) as e:
            print(f"{e}\nRun `uv run ectoquant doctor` to see what this computer can run.", file=sys.stderr)
            return 1
        if not chat.use_cartridges(eng, a.ecpl, a.folder):
            return 1
        return chat.run(eng, effort=a.effort, max_tokens=a.max_tokens, temperature=a.temperature, system=a.system)
    if a.cmd == "serve":
        from . import server

        return server.run(model, host=a.host, port=a.port, effort=a.effort, max_tokens=a.max_tokens, ecpl=a.ecpl,
                          folder=a.folder, cors_origins=a.cors_origin,
                          allow_request_folders=a.allow_request_folders, allow_lan=a.allow_lan)
    return 2


def pick(a):
    """The model to run, announced on the first line: (file, 0), or (None, exit code)."""
    from . import models

    f, code = models.resolve(a.model, a.models_dir, gate=cannot_run)
    if f is not None:
        print(models.describe(f), flush=True)
    return f, code


def cannot_run():
    """Why Qwen4-35B-A3B cannot run on this computer, or None; asked before offering a download."""
    from . import doctor

    status, why = doctor.qwen4_ok()
    if status == "YES":
        return None
    msg = f"Qwen4-35B-A3B cannot run here ({status}): {why}. Run uv run ectoquant doctor for what this computer can run."
    hint = doctor.qwen35_hint()
    return msg + (f"\n{hint}" if hint else "")


def entry():
    try:
        code = main()
    except KeyboardInterrupt:
        print()
        code = 130
    sys.exit(code)


if __name__ == "__main__":
    entry()
