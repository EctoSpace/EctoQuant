#!/usr/bin/env python3
"""Show that per-tensor content hashes (spec 3.2) catch a one-byte change inside a tensor.

Makes an APFS clone of the v2 file (copy-on-write, so it costs one block of disk), flips one byte in the middle of one
quantized tensor, runs `inspect_ecqf.py --deep` on the clone and requires it to fail with a per-tensor mismatch naming
that tensor. The clone is always deleted. Exit 0 only if the tamper is caught as expected.
"""
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "python"))
import ecqformat as ef  # noqa: E402

SRC = ROOT / "models/qwen3.8-27b-v2.ecqf"
CLONE = ROOT / "models/v2_tamper_test.ecqf"
NAME = "model.layers.30.mlp.down_proj.qweight"


def main() -> int:
    if CLONE.exists():
        raise SystemExit(f"{CLONE.name} already exists; remove it first")
    bm = ef.open_base(SRC, None)
    name, t = NAME, bm.manifest["tensors"][NAME]
    if "sha256" not in t:
        raise SystemExit("source file has no per-tensor content hashes")
    pos = t["offset"] + t["nbytes"] // 2
    subprocess.run(["cp", "-c", str(SRC), str(CLONE)], check=True)
    try:
        with open(CLONE, "r+b") as f:
            f.seek(pos)
            b = f.read(1)
            f.seek(pos)
            f.write(bytes([b[0] ^ 0x01]))
        r = subprocess.run([sys.executable, "-B", "python/inspect_ecqf.py", str(CLONE.relative_to(ROOT)), "--deep"],
                           capture_output=True, text=True, cwd=ROOT)
        out = r.stdout + r.stderr
        caught = r.returncode != 0 and f"{name}: tensor SHA-256 mismatch" in out
        other = [ln for ln in out.splitlines() if "mismatch" in ln and name not in ln]
        res = {"tensor": name, "byte_offset_in_tensor": t["nbytes"] // 2, "inspect_exit": r.returncode,
               "caught_by_per_tensor_hash": caught, "other_mismatch_lines": other[:5]}
        print(json.dumps(res, indent=1))
        (ROOT / "experiments/requant/results/tamper_check.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
        return 0 if caught else 1
    finally:
        CLONE.unlink(missing_ok=True)


if __name__ == "__main__":
    sys.exit(main())
