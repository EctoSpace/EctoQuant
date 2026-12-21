"""ectoquant start: check this computer, find the model (or offer to download Qwen4-35B-A3B where it runs), check
every tensor hash once, then open the chat (or the server with --serve). A Qwen3.5 model already here (native runner)
starts too where Qwen4-35B-A3B cannot. A version 1 .ecqf (Qwen3.5, Qwen3.8) is checked by python/inspect_ecqf.py
--deep, a Qwen4 file by its own reader."""

from __future__ import annotations

import hashlib
import json
import sys
import time
from pathlib import Path

from . import doctor
from .engine import QWEN4_DIR

PY_DIR = Path(__file__).resolve().parents[1] / "python"


def verify(model: Path, force=False) -> bool:
    """Check every tensor's SHA-256 against the file's own manifest. The result is cached next to the file for this
    exact size, modification time, and 128-byte header (including bytes [64:128], the fingerprint and manifest hash),
    so later starts skip the multi-GiB read. Pass force=True (--recheck) or inspect_ecqf.py --deep for an uncached check."""
    st = model.stat()
    with open(model, "rb") as fh:
        head = fh.read(128)
    if len(head) < 128:
        print(f"{model} is shorter than a 128-byte .ecqf header.", file=sys.stderr)
        return False
    is_v1 = head[:4] == b"ECQF" and int.from_bytes(head[4:6], "little") == 1
    fp_hex = head[64:96].hex() if is_v1 else head[44:76].hex()
    stamp = model.with_name(model.name + ".verified.json")
    key = {"size": st.st_size, "mtime_ns": st.st_mtime_ns, "header_64_128": head[64:128].hex(),
           "header_sha256": hashlib.sha256(head).hexdigest()}
    if not force and stamp.exists():
        try:
            old = json.loads(stamp.read_text())
            if {k: old.get(k) for k in key} == key and old.get("bad") == 0:
                print(f"Hashes cached from {old.get('checked')} ({old.get('tensors')} tensors, 0 bad, "
                      f"fingerprint {fp_hex[:16]}...{fp_hex[-8:]}; add --recheck to hash every tensor again).", flush=True)
                return True
        except (OSError, json.JSONDecodeError):
            pass
    if is_v1:
        return _verify_v1(model, stamp, key, fp_hex)
    sys.path.insert(0, str(QWEN4_DIR))
    import ecq4_format as E

    rd = E.Reader(model)  # also checks the file size and the manifest checksum
    names = list(rd.tensors)
    total = sum(rd.tensors[n]["nbytes"] for n in names)
    done = bad = 0
    t0, shown, tty = time.perf_counter(), -1, sys.stdout.isatty()
    for i in range(0, len(names), 64):
        part = names[i: i + 64]
        bad += rd.verify(part)
        done += sum(rd.tensors[n]["nbytes"] for n in part)
        pct = int(100 * done / total)
        if pct // 10 != shown:
            shown = pct // 10
            print(f"\rChecking tensor hashes: {pct:3d}%", end="" if tty else "\n", flush=True)
    secs = round(time.perf_counter() - t0)
    print(f"{chr(13) if tty else ''}Checking tensor hashes: {len(names)} tensors, {bad} bad, {secs} s "
          f"(manifest sha256 {fp_hex})", flush=True)
    if bad:
        print("The file does not match its own hashes. Delete it and run start again to download it anew.", file=sys.stderr)
        return False
    stamp.write_text(json.dumps({**key, "tensors": len(names), "bad": 0, "seconds": secs, "checked": time.strftime("%Y-%m-%d %H:%M")}))
    return True


def _verify_v1(model: Path, stamp: Path, key: dict, fp_hex: str) -> bool:
    if str(PY_DIR) not in sys.path:
        sys.path.insert(0, str(PY_DIR))
    import inspect_ecqf

    print("Checking tensor hashes ...", flush=True)
    t0 = time.perf_counter()
    rep, c = inspect_ecqf.inspect_base(model, None, True)
    secs = round(time.perf_counter() - t0)
    print(f"Checking tensor hashes: {rep['tensors_total']} tensors, {c.passed} checks, {len(c.failures)} failed, {secs} s "
          f"(fingerprint {fp_hex})", flush=True)
    if c.failures:
        for msg in c.failures[:5]:
            print(f"  {msg}", file=sys.stderr)
        print("The file does not match its own hashes. Delete it and download it again.", file=sys.stderr)
        return False
    stamp.write_text(json.dumps({**key, "tensors": rep["tensors_total"], "bad": 0, "seconds": secs, "checked": time.strftime("%Y-%m-%d %H:%M")}))
    return True


def run(model=None, models_dirs=(), serve=False, force=False, recheck=False, **launch):
    from . import models
    from .backend import kind_of

    status, why = doctor.qwen4_ok()
    refuse = None
    if status != "YES" and not force:
        hint = ", or add --force to try anyway." if status == "UNTESTED" else "."
        refuse = (f"Qwen4-35B-A3B cannot run here ({status}): {why}\nRun `uv run ectoquant doctor` for what this "
                  f"computer can run{hint}")
        q35 = doctor.qwen35_hint()
        if q35:
            refuse += f"\n{q35}"
    # A Qwen3.5 model already here runs on the native runner even where Qwen4-35B-A3B cannot; only the Qwen4 download
    # offer and Qwen4 itself are held back.
    model, code = models.resolve(model, models_dirs, gate=lambda: refuse)
    if model is None:
        return code
    if refuse and kind_of(model) not in models.CUDA_TYPES:
        print(refuse, file=sys.stderr)
        return 1
    print(models.describe(model), flush=True)
    if not verify(model, force=recheck):
        return 1
    if serve:
        from . import server

        launch.pop("temperature", None)
        return server.run(model, **launch)
    from . import chat
    from .backend import open_engine

    print(f"Loading the model ({models.gib(model):.0f} GiB) ...", flush=True)
    eng = open_engine(model, default_effort=launch.get("effort", "off"))
    if not chat.use_cartridges(eng, launch.get("ecpl"), launch.get("folder")):
        return 1
    return chat.run(eng, effort=launch.get("effort", "off"), max_tokens=launch.get("max_tokens", 4096),
                    temperature=launch.get("temperature"))
