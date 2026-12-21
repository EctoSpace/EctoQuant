#!/usr/bin/env python3
"""Milestone 1 self-test on a tiny synthetic .hsos3 (stdlib only, no large files touched).

Builds an HS-OS v3 file with every module type (int8_embedding, dense bf16, 4-bit and 3-bit qlinear with
zero phase plates, Rademacher masks), wraps it into .ecqf + identity .ecpl (clone mode on macOS, copy elsewhere), verifies both with
inspect_ecqf.py, then injects corruptions and checks each one is caught.

  python3 -B python/tests/test_m1.py
"""

from __future__ import annotations

import hashlib
import json
import os
import random
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
PY = HERE.parent
sys.path.insert(0, str(PY))
import ecqformat as ef  # noqa: E402


def write_hsos3(d: Path) -> Path:
    rng = random.Random(7)
    tensors: dict = {}
    blobs: list[tuple[int, bytes]] = []
    pos = ef.HEADER_SIZE

    def add(name: str, dtype: str, shape: list[int], raw: bytes) -> None:
        nonlocal pos
        pos += ef.pad128(pos)
        tensors[name] = {"dtype": dtype, "shape": shape, "offset": pos, "nbytes": len(raw)}
        blobs.append((pos, raw))
        pos += len(raw)

    def rnd(n: int) -> bytes:
        return bytes(rng.getrandbits(8) for _ in range(n))

    V, H, I = 64, 256, 512
    modules: dict = {"model.embed_tokens": {"type": "int8_embedding", "num_embeddings": V, "embedding_dim": H,
                                            "weight_q": "model.embed_tokens.weight_q",
                                            "weight_scale": "model.embed_tokens.weight_scale"}}
    add("model.embed_tokens.weight_q", "i8", [V, H], rnd(V * H))
    add("model.embed_tokens.weight_scale", "f16", [V, 1], rnd(V * 2))
    add("model.norm.weight", "bf16", [H], rnd(H * 2))
    modules["model.norm.weight"] = {"type": "dense", "tensor": "model.norm.weight"}
    rad = []
    for dim, seed in ((H, 0), (I, 0), (H, 1)):
        add(f"rademacher.{dim}.{seed}", "u8", [dim // 8], rnd(dim // 8))
        rad.append({"dim": dim, "seed": seed, "tensor": f"rademacher.{dim}.{seed}"})
    for name, o, i, bits, seed, plate in (("model.layers.0.mlp.up_proj", I, H, 4, 0, True),
                                         ("model.layers.0.mlp.down_proj", H, I, 3, 0, True),
                                         ("lm_head", V, H, 4, 1, False)):
        words = i // 8 if bits == 4 else 3 * i // 32
        add(f"{name}.qweight", "u32", [o, words], rnd(o * words * 4))
        add(f"{name}.scales", "f16", [o, i // 128], rnd(o * (i // 128) * 2))
        add(f"{name}.zeros", "f16", [o, i // 128], rnd(o * (i // 128) * 2))
        if plate:
            add(f"{name}.phase_theta", "f32", [2, i // 2], bytes(2 * (i // 2) * 4))
        modules[name] = {"type": "qlinear", "out": o, "in": i, "bits": bits, "group_size": 128, "block_size": 128,
                         "rademacher_seed": seed, "layer": 0, "qweight": f"{name}.qweight",
                         "scales": f"{name}.scales", "zeros": f"{name}.zeros",
                         "phase_theta": f"{name}.phase_theta" if plate else None,
                         "phase_strides": [64, 1] if plate else []}
    pos += ef.pad128(pos)
    manifest = {"format": "hsos3", "version": 1, "model_id": "synthetic/tiny", "hf_architecture": "synthetic",
                "text_config": {}, "group_map": {"G": 1}, "shared_groups": [], "rademacher": rad,
                "modules": modules, "tensors": tensors}
    src = d / "src"
    src.mkdir()
    p = src / "model.hsos3"
    with open(p, "wb") as f:
        f.write(struct.pack(ef.HSOS3_FMT, ef.HSOS3_MAGIC, 1, 128, len(tensors), 128, pos,
                            ef.tensor_table_sha256(tensors), b"\x00" * 56))
        for off, raw in blobs:
            f.seek(off)
            f.write(raw)
        f.truncate(pos)
    (src / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    (src / "config.json").write_text("{}", encoding="utf-8")
    return p


def run(*args: str, env: dict | None = None) -> subprocess.CompletedProcess:
    return subprocess.run([sys.executable, "-B", *args], capture_output=True, text=True,
                          env=None if env is None else {**os.environ, **env})


def main() -> int:
    fails = 0

    def expect(cond: bool, msg: str) -> None:
        nonlocal fails
        print(("PASS " if cond else "FAIL ") + msg)
        fails += 0 if cond else 1

    # RS sanity: clean codewords have zero syndromes, a flipped byte does not
    data = bytes(range(256)) * 3
    par = ef.rs_detached_parity(data, 64)
    expect(ef.rs_detached_verify(data, par, 64) == 0 and len(par) == 64 * 5, "RS(255,191) detached parity clean")
    bad = bytearray(data)
    bad[300] ^= 0x5A
    expect(ef.rs_detached_verify(bytes(bad), par, 64) == 1, "RS detects a single corrupted byte in block 2")

    with tempfile.TemporaryDirectory(dir=os.environ.get("TMPDIR")) as td:
        d = Path(td)
        src = write_hsos3(d)
        src_sha = hashlib.sha256(src.read_bytes()).hexdigest()
        r = run(str(PY / "inspect_ecqf.py"), str(src))
        expect(r.returncode == 0, "inspect synthetic .hsos3")
        out = d / "models" / "tiny.ecqf"
        # APFS clone on macOS; elsewhere a byte copy, with no free-space margin needed for a 150 KB file
        mode = ["--mode", "clone"] if sys.platform == "darwin" else ["--mode", "copy", "--min-free-gib", "0"]
        r = run(str(PY / "wrap_ecqf.py"), "--src", str(src), "--out", str(out), *mode)
        expect(r.returncode == 0, f"wrap ({mode[1]} mode)" + ("" if r.returncode == 0 else "\n" + r.stdout + r.stderr))
        expect(hashlib.sha256(src.read_bytes()).hexdigest() == src_sha, "source .hsos3 unchanged after wrap")
        r = run(str(PY / "inspect_ecqf.py"), str(out), "--deep")
        expect(r.returncode == 0, "inspect --deep wrapped .ecqf")
        s, o = src.read_bytes(), out.read_bytes()
        bm = ef.open_base(out)
        expect(s[128:] == o[128:bm.data_end], "tensor region byte-identical to source")
        expect(all("sha256" in t for t in bm.manifest["tensors"].values()), "every wrapped tensor carries sha256")
        expect(bm.fingerprint == ef.tensor_table_sha256(bm.manifest["tensors"])
               and bm.fingerprint != ef.open_base(src).fingerprint, "fingerprint upgraded from layout-only to content-bound")
        ecpl = out.parent / "identity.ecpl"
        r = run(str(PY / "inspect_ecqf.py"), str(ecpl), "--base", str(out))
        expect(r.returncode == 0, f"inspect identity.ecpl ({ecpl.stat().st_size} bytes) bound to .ecqf")
        e = ef.read_ecpl(ecpl.read_bytes())
        expect(all(not any(p.q) for p in e["plates"]) and len(e["plates"]) == 2, "identity cartridge all-zero, 2 plates")
        r = run(str(PY / "wrap_ecqf.py"), "--src", str(src), "--out", str(src.parent / "x.ecqf"))
        expect(r.returncode == 2, "wrap refuses to write into the source folder")
        r = run(str(PY / "wrap_ecqf.py"), "--src", str(src), "--out", str(d / "models" / "big.ecqf"), "--mode", "copy",
                "--min-free-gib", "1000000")
        expect(r.returncode == 3 and not (d / "models" / "big.ecqf").exists(), "copy mode refuses without free space")
        reps = []
        for i in (1, 2):
            rp = d / f"repro{i}" / "tiny.ecqf"
            rr = run(str(PY / "wrap_ecqf.py"), "--src", str(src), "--out", str(rp), *mode, env={"SOURCE_DATE_EPOCH": "1797638400"})
            reps.append((rr.returncode, rp.read_bytes() if rp.exists() else b"",
                         (rp.parent / "identity.ecpl").read_bytes() if (rp.parent / "identity.ecpl").exists() else b""))
        expect(all(x[0] == 0 and x[1] and x[2] for x in reps) and reps[0][1:] == reps[1][1:]
               and b'"created_utc":"2026-12-19T00:00:00Z"' in reps[0][1],
               "SOURCE_DATE_EPOCH gives byte-identical .ecqf and .ecpl")

        # corruption cases
        def corrupt(path: Path, off: int, name: str, extra: list[str] | None = None) -> None:
            b = bytearray(path.read_bytes())
            b[off] ^= 0xFF
            bp = path.with_name("bad_" + path.name)
            bp.write_bytes(b)
            rr = run(str(PY / "inspect_ecqf.py"), str(bp), *(extra or []))
            expect(rr.returncode == 1, f"detects corruption: {name}")
            bp.unlink()

        T = bm.manifest["tensors"]
        gapped = min((t for t in T.values() if (t["offset"] + t["nbytes"]) % 128), key=lambda t: t["offset"])
        corrupt(out, gapped["offset"] + gapped["nbytes"] + 1, "nonzero alignment padding")
        corrupt(out, bm.header["manifest_offset"] + 40, "manifest trailer byte")
        corrupt(out, T["lm_head.qweight"]["offset"] + 5, "tensor data byte (--deep)", ["--deep"])
        corrupt(out, 20, "header tensor count")
        corrupt(ecpl, 130, "ecpl payload byte")
        corrupt(ecpl, 40, "ecpl header (fingerprint)")
    print(f"\n{'ALL PASS' if not fails else str(fails) + ' FAILED'}")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
