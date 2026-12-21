#!/usr/bin/env python3
"""Lossless, zero-reconversion wrap (or content-hash re-wrap) of an HS-OS v3 `model.hsos3` (+ `manifest.json`)
or an existing layout-only `.ecqf` into a content-hashed EctoQuant `.ecqf`, plus an identity `.ecpl` cartridge
(theta = 0) bound to it.

Tensor bytes are never re-encoded: the output keeps every tensor at its original absolute offset, populates mandatory
per-tensor SHA-256 hashes in `manifest["tensors"]`, recomputes the content-bound header fingerprint over the hashed
tensor table, rewrites the 128-byte header, and writes the manifest trailer. The source is opened read-only.

Modes:
  clone   APFS copy-on-write clone (clonefile(2)); costs ~1 page + the trailer on disk. Default on macOS; elsewhere
          it falls back to copy.
  copy    full byte copy; refused unless free space >= source size + --min-free-gib. Default off macOS.
  none    write only the identity .ecpl for an already content-hashed base file.

The only time-dependent bytes are the `created_utc` stamps in the manifest and the identity .ecpl. Set SOURCE_DATE_EPOCH
(seconds since 1970, UTC) to fix them: the same source then gives byte-identical .ecqf and .ecpl files, so a published
file SHA-256 can be reproduced from the `created_utc` its manifest records.

  python3 -B python/wrap_ecqf.py --src HSOS3/Qwen__Qwen3.8-27B_hsos_v3/model.hsos3 --out models/qwen3.8-27b.ecqf
"""

from __future__ import annotations

import argparse
import copy
import ctypes
import ctypes.util
import datetime as dt
import hashlib
import json
import os
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ecqformat as ef  # noqa: E402

SIDECARS = ("config.json", "tokenizer.json", "tokenizer_config.json", "chat_template.jinja",
            "generation_config.json", "vocab.json", "merges.txt")
STALE_ARCH = "HS-OS v3 (Cross-Layer Shared Rotated Dictionary + Butterfly Phase)"
FIXED_ARCH = "HS-OS v3 (Block-Rotated Quantization + 2-Stage Givens Plate)"


def created_utc() -> str:
    """UTC stamp for the manifest and the .ecpl: SOURCE_DATE_EPOCH when set (reproducible wraps), else now."""
    sde = os.environ.get("SOURCE_DATE_EPOCH", "").strip()
    t = dt.datetime.fromtimestamp(int(sde), dt.timezone.utc) if sde else dt.datetime.now(dt.timezone.utc)
    return t.strftime("%Y-%m-%dT%H:%M:%SZ")


def clonefile(src: Path, dst: Path) -> None:
    if sys.platform != "darwin":
        raise OSError("clonefile is only available on macOS")
    libc_name = ctypes.util.find_library("c")
    if not libc_name:
        raise OSError("libc not found for clonefile")
    libc = ctypes.CDLL(libc_name, use_errno=True)
    if not hasattr(libc, "clonefile"):
        raise OSError("clonefile symbol unavailable")
    if libc.clonefile(os.fsencode(src), os.fsencode(dst), 0) != 0:
        err = ctypes.get_errno()
        raise OSError(err, f"clonefile failed: {os.strerror(err)}")


def hash_tensors_and_region(src: Path, bm: ef.BaseModel, compute_region: bool) -> tuple[dict, str | None]:
    """Stream src once from HEADER_SIZE to data_end, filling every tensor's sha256 and optional region sha256."""
    tensors = copy.deepcopy(bm.manifest["tensors"])
    order = sorted(tensors.items(), key=lambda kv: kv[1]["offset"])
    reg = hashlib.sha256() if compute_region else None
    with open(src, "rb") as f:
        pos = ef.HEADER_SIZE
        f.seek(pos)
        for name, t in order:
            off, nb = int(t["offset"]), int(t["nbytes"])
            if off > pos:
                gap = f.read(off - pos)
                if reg is not None:
                    reg.update(gap)
                pos = off
            elif off < pos:
                raise ValueError(f"{name}: overlapping tensor offset {off} < {pos}")
            th = hashlib.sha256()
            left = nb
            while left > 0:
                buf = f.read(min(16 << 20, left))
                if not buf:
                    raise IOError(f"unexpected EOF inside tensor {name}")
                th.update(buf)
                if reg is not None:
                    reg.update(buf)
                left -= len(buf)
            t["sha256"] = th.hexdigest()
            pos += nb
        if pos < bm.data_end:
            tail = f.read(bm.data_end - pos)
            if reg is not None:
                reg.update(tail)
    return tensors, (reg.hexdigest() if reg is not None else None)


def _fix_arch_label(obj: dict | None, g_val: int) -> None:
    if isinstance(obj, dict) and g_val == 1 and obj.get("architecture") == STALE_ARCH:
        obj["architecture"] = FIXED_ARCH


def build_manifest(bm: ef.BaseModel, src: Path, tensors: dict, fp: bytes, region_sha: str | None,
                   sidecars_dir: Path | None, hf_revision: str | None) -> dict:
    hdr = ef.read_header_bytes(src)
    old_ecqf = (bm.manifest.get("ecqf") or {}) if bm.kind == "ecqf" else {}
    old_prov = old_ecqf.get("provenance") or {}
    meta_path = src.parent / "hsos_v3_metadata.json"
    quant = copy.deepcopy(old_prov.get("quantization")) if old_prov.get("quantization") else (
        json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else None
    )
    m = copy.deepcopy(bm.manifest)
    m["tensors"] = tensors
    g_val = int((m.get("group_map") or {}).get("G", 1))
    _fix_arch_label(m, g_val)
    _fix_arch_label(quant, g_val)

    sdir = sidecars_dir
    if sdir is None:
        cand = src.with_name(src.stem + ".sidecars")
        sdir = cand if cand.is_dir() else src.parent
    pinned = dict(old_prov.get("sidecar_sha256") or {})
    for n in SIDECARS:
        if (sdir / n).is_file():
            # Keep unpinned generation_config.json out when re-wrapping an existing .ecqf that did not pin it,
            # unless wrapping fresh from .hsos3.
            if bm.kind == "ecqf" and old_prov.get("sidecar_sha256") and n not in old_prov["sidecar_sha256"]:
                continue
            pinned[n] = ef.sha256_file(sdir / n)

    rev = hf_revision if hf_revision is not None else old_prov.get("hf_revision")
    source_info = {
        "format": bm.kind,
        "version": bm.header.get("version", bm.header.get("version_major", 1)),
        "file_bytes": bm.file_size,
        "header_sha256": hashlib.sha256(hdr).hexdigest(),
        "parent_fingerprint": bm.fingerprint.hex(),
        "tensor_region_sha256": region_sha or (old_ecqf.get("source") or {}).get("tensor_region_sha256"),
    }
    m["ecqf"] = {
        "spec": "EctoQuant v1.0",
        "wrapped_by": f"ectoquant-py wrap_ecqf.py {ef.VERSION}",
        "created_utc": created_utc(),
        "source": source_info,
        "provenance": {
            "model_id": m.get("model_id") or old_prov.get("model_id"),
            "hf_revision": rev,
            "hf_revision_note": None if rev else "not recorded at conversion time",
            "base_fingerprint": fp.hex(),
            "quantization": quant,
            "sidecar_sha256": pinned,
        },
    }
    return m


def identity_ecpl(manifest: dict, fp: bytes) -> bytes:
    plates = [ef.Plate(name, list(d["phase_strides"]), d["in"] // 2, 0.0, bytes(len(d["phase_strides"]) * (d["in"] // 2)))
              for name, d in ef.plated_modules(manifest)]
    meta = {"name": "identity", "theta": 0.0, "note": "all deltas zero; exact identity plate",
            "created_utc": created_utc()}
    return ef.build_ecpl(plates, fp, meta)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", type=Path, required=True, help="source model.hsos3 or layout-only .ecqf (read-only)")
    ap.add_argument("--manifest", type=Path, help="source manifest.json (default: sibling of --src for .hsos3)")
    ap.add_argument("--sidecars-dir", type=Path, default=None, help="folder with tokenizer/config sidecars")
    ap.add_argument("--hf-revision", default=None, help="upstream Hugging Face commit SHA for provenance.hf_revision")
    ap.add_argument("--out", type=Path, required=True, help="output .ecqf path")
    ap.add_argument("--ecpl-out", type=Path, help="identity cartridge path (default: <out dir>/identity.ecpl)")
    default_mode = "clone" if sys.platform == "darwin" else "copy"
    ap.add_argument("--mode", choices=("clone", "copy", "none"), default=default_mode,
                    help="clone (macOS APFS CoW, default on macOS), copy (default elsewhere), or none")
    ap.add_argument("--min-free-gib", type=float, default=20.0, help="copy mode: free space to keep after copying")
    ap.add_argument("--no-region-hash", action="store_true", help="skip SHA-256 of the full tensor region")
    ap.add_argument("--dry-run", action="store_true", help="report the plan and disk numbers, write nothing")
    a = ap.parse_args()

    src = a.src.resolve()
    out = a.out.resolve()
    ecpl_out = (a.ecpl_out or out.parent / "identity.ecpl").resolve()
    for p in (out, ecpl_out):
        if src.parent == p.parent or src.parent in p.parents:
            print(f"refusing to write {p} inside the read-only source folder {src.parent}")
            return 2
    bm = ef.open_base(src, a.manifest)
    if bm.kind not in ("hsos3", "ecqf"):
        print(f"{src} is not an .hsos3 or .ecqf file")
        return 2

    out.parent.mkdir(parents=True, exist_ok=True)
    free = shutil.disk_usage(out.parent).free
    print(f"source        {src}  {bm.file_size:,} bytes ({bm.file_size / 2**30:.2f} GiB, kind={bm.kind})")
    print(f"free space    {free:,} bytes ({free / 2**30:.2f} GiB) on the output volume")
    mode = a.mode
    if mode == "clone" and sys.platform != "darwin":
        print(f"note          clone mode is macOS APFS only; falling back to copy on {sys.platform}")
        mode = "copy"
    print(f"mode          {mode}")
    if mode == "copy" and free < bm.file_size + a.min_free_gib * 2**30:
        print(f"refusing copy: needs {bm.file_size / 2**30:.2f} GiB + {a.min_free_gib} GiB margin")
        return 3
    if a.dry_run:
        return 0

    if mode == "none":
        if not all("sha256" in t for t in bm.manifest["tensors"].values()):
            print("refusing --mode none on a base without per-tensor sha256 hashes")
            return 2
        ecpl = identity_ecpl(bm.manifest, bm.fingerprint)
        ecpl_out.write_bytes(ecpl)
        print(f"wrote         {ecpl_out}  {len(ecpl):,} bytes (identity, {len(ef.plated_modules(bm.manifest))} plates)")
        return 0

    tensors, region_sha = hash_tensors_and_region(src, bm, compute_region=not a.no_region_hash)
    if region_sha:
        print(f"source region sha256 {region_sha}")
    fp = ef.tensor_table_sha256(tensors)
    print(f"content-bound fingerprint {fp.hex()} ({len(tensors)} per-tensor sha256 hashes)")

    manifest = build_manifest(bm, src, tensors, fp, region_sha, a.sidecars_dir, a.hf_revision)
    ecpl = identity_ecpl(manifest, fp)
    ecpl_out.write_bytes(ecpl)
    print(f"wrote         {ecpl_out}  {len(ecpl):,} bytes (identity, {len(ef.plated_modules(manifest))} plates)")

    mbytes = json.dumps(manifest, separators=(",", ":")).encode("utf-8")
    data_end = bm.data_end
    total = data_end + len(mbytes) + ef.pad128(len(mbytes))
    header = ef.pack_ecqf_header(len(tensors), data_end, len(mbytes), total, fp, hashlib.sha256(mbytes).digest())

    tmp = out.with_name(out.name + ".partial")
    if tmp.exists():
        tmp.unlink()
    if mode == "clone":
        clonefile(src, tmp)
    else:
        shutil.copyfile(src, tmp)
    os.chmod(tmp, 0o644)
    with open(tmp, "r+b") as f:
        if f.read(ef.HEADER_SIZE) != ef.read_header_bytes(src):
            raise RuntimeError("destination header does not match source after clone/copy")
        f.seek(data_end)
        f.write(mbytes + b"\x00" * ef.pad128(len(mbytes)))
        f.truncate(total)
        f.seek(0)
        f.write(header)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, out)
    print(f"wrote         {out}  {total:,} bytes (manifest trailer {len(mbytes):,} bytes)")
    print(f"free space    {shutil.disk_usage(out.parent).free / 2**30:.2f} GiB after wrap")
    return 0


if __name__ == "__main__":
    sys.exit(main())
