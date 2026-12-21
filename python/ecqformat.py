"""EctoQuant v1 format primitives (standard library only: struct, json, hashlib, zlib).

Reads `.ecqf` (EctoQuant base model) and raw HS-OS v3 `.hsos3` (+ sibling manifest.json),
and reads/writes `.ecpl` (Butterfly Phase Cartridge). See spec/FORMAT_SPEC.md.
"""

from __future__ import annotations

import hashlib
import json
import struct
import zlib
from dataclasses import dataclass
from pathlib import Path
from typing import Any

VERSION = "0.1.0"
ALIGN = 128
HEADER_SIZE = 128

HSOS3_MAGIC = b"HSOS3\x00\x00\x00"
HSOS3_FMT = "<8sIIQQQ32s56s"

ECQF_MAGIC = b"ECQF"
ECQF_FMT = "<4sHHIIQQQQQQ32s32s"
ECQF_FLAG_HSOS3_IDENTICAL = 1

ECPL_MAGIC = b"ECPL"
ECPL_FMT = "<4sHHIIQQ32sIHHQ32sI12s"
ECPL_FLAG_ZLIB = 1
ECPL_FLAG_RS = 2
RS_N = 255
RS_NSYM_DEFAULT = 64

for _fmt in (HSOS3_FMT, ECQF_FMT, ECPL_FMT):
    assert struct.calcsize(_fmt) == HEADER_SIZE, _fmt

ITEMSIZE = {"u32": 4, "i32": 4, "f16": 2, "bf16": 2, "f32": 4, "i8": 1, "u8": 1}


def tensor_table_sha256(tensors: dict) -> bytes:
    canon = json.dumps(tensors, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(canon).digest()


def pad128(n: int) -> int:
    return (-n) % ALIGN


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


class SidecarError(ValueError):
    pass


def verify_sidecars(manifest: dict, directory: Path, required: tuple[str, ...]) -> dict[str, str]:
    """Check sidecar files against the model's pinned provenance.sidecar_sha256. Every name in `required` must be
    pinned, present and matching; every other pinned file that is present must match. Fails closed."""
    pins = ((manifest.get("ecqf") or {}).get("provenance") or {}).get("sidecar_sha256") or {}
    if not pins:
        raise SidecarError("model carries no pinned sidecar hashes (provenance.sidecar_sha256); wrap it with python/wrap_ecqf.py")
    checked = {}
    for name in required:
        if name not in pins:
            raise SidecarError(f"sidecar {name} is not pinned by the model")
    for name, want in pins.items():
        p = Path(directory) / name
        if not p.is_file():
            if name in required:
                raise SidecarError(f"missing required sidecar {p}")
            continue
        got = sha256_file(p)
        if got != want:
            raise SidecarError(f"sidecar SHA-256 mismatch for {p} (pinned {want}, found {got})")
        checked[name] = got
    return checked


def sha256_range(f, start: int, end: int, chunk: int = 16 << 20) -> str:
    h = hashlib.sha256()
    f.seek(start)
    left = end - start
    while left > 0:
        buf = f.read(min(chunk, left))
        if not buf:
            raise IOError("unexpected EOF while hashing")
        h.update(buf)
        left -= len(buf)
    return h.hexdigest()


# =============================================================================================
# Base model (.ecqf / .hsos3)
# =============================================================================================


@dataclass
class BaseModel:
    path: Path
    kind: str  # "ecqf" or "hsos3"
    header: dict[str, Any]
    manifest: dict[str, Any]
    manifest_bytes: bytes
    file_size: int
    data_offset: int
    data_end: int
    fingerprint: bytes  # canonical tensor table SHA-256 as stored in the header


def read_header_bytes(path: Path) -> bytes:
    with open(path, "rb") as f:
        raw = f.read(HEADER_SIZE)
    if len(raw) != HEADER_SIZE:
        raise ValueError(f"{path}: shorter than a 128-byte header")
    return raw


def open_base(path: Path, manifest_path: Path | None = None) -> BaseModel:
    """Open an .ecqf or .hsos3 file and its manifest; header-level checks only (see inspect for the rest)."""
    path = Path(path)
    raw = read_header_bytes(path)
    file_size = path.stat().st_size
    if raw[:8] == HSOS3_MAGIC:
        magic, ver, align, count, first, size, sha, _res = struct.unpack(HSOS3_FMT, raw)
        mpath = Path(manifest_path) if manifest_path else path.parent / "manifest.json"
        mbytes = mpath.read_bytes()
        hdr = {"magic": magic, "version": ver, "alignment": align, "tensor_count": count,
               "data_offset": first, "file_size": size, "tensor_table_sha256": sha.hex(), "manifest_path": str(mpath)}
        return BaseModel(path, "hsos3", hdr, json.loads(mbytes), mbytes, file_size, first, size, sha)
    if raw[:4] == ECQF_MAGIC:
        (magic, vmaj, vmin, align, flags, count, first, dend, moff, mlen, size, sha, msha) = struct.unpack(ECQF_FMT, raw)
        with open(path, "rb") as f:
            f.seek(moff)
            mbytes = f.read(mlen)
        if len(mbytes) != mlen:
            raise ValueError("manifest trailer truncated")
        hdr = {"magic": magic, "version": f"{vmaj}.{vmin}", "version_major": vmaj, "alignment": align, "flags": flags,
               "tensor_count": count, "data_offset": first, "data_end": dend, "manifest_offset": moff,
               "manifest_nbytes": mlen, "file_size": size, "tensor_table_sha256": sha.hex(), "manifest_sha256": msha.hex()}
        return BaseModel(path, "ecqf", hdr, json.loads(mbytes), mbytes, file_size, first, dend, sha)
    raise ValueError(f"{path}: unknown magic {raw[:8]!r} (expected ECQF or HSOS3)")


def pack_ecqf_header(count: int, data_end: int, manifest_nbytes: int, file_size: int,
                     fingerprint: bytes, manifest_sha: bytes, flags: int = ECQF_FLAG_HSOS3_IDENTICAL) -> bytes:
    return struct.pack(ECQF_FMT, ECQF_MAGIC, 1, 0, ALIGN, flags, count, HEADER_SIZE, data_end,
                       data_end, manifest_nbytes, file_size, fingerprint, manifest_sha)


# =============================================================================================
# Reed-Solomon RS(255, 255 - nsym) over GF(2^8), prim 0x11d, generator 2, fcr 0 (reedsolo defaults)
# =============================================================================================

_GF_EXP = [0] * 512
_GF_LOG = [0] * 256
_x = 1
for _i in range(255):
    _GF_EXP[_i] = _x
    _GF_LOG[_x] = _i
    _x <<= 1
    if _x & 0x100:
        _x ^= 0x11D
for _i in range(255, 512):
    _GF_EXP[_i] = _GF_EXP[_i - 255]


def _gf_mul(a: int, b: int) -> int:
    if a == 0 or b == 0:
        return 0
    return _GF_EXP[_GF_LOG[a] + _GF_LOG[b]]


def _rs_generator(nsym: int) -> list[int]:
    g = [1]
    for i in range(nsym):
        root = _GF_EXP[i]  # fcr = 0, generator 2
        out = [0] * (len(g) + 1)
        for j, c in enumerate(g):
            out[j] ^= c
            out[j + 1] ^= _gf_mul(c, root)
        g = out
    return g


def rs_parity(msg: bytes, nsym: int) -> bytes:
    """Systematic RS parity of one message (len <= 255 - nsym), highest-degree coefficient first."""
    gen = _rs_generator(nsym)
    rem = list(msg) + [0] * nsym
    for i in range(len(msg)):
        coef = rem[i]
        if coef:
            for j in range(1, len(gen)):
                rem[i + j] ^= _gf_mul(gen[j], coef)
    return bytes(rem[len(msg):])


def rs_syndromes_ok(msg: bytes, parity: bytes) -> bool:
    """True when codeword msg||parity has all-zero syndromes (no detectable error)."""
    cw = list(msg) + list(parity)
    for i in range(len(parity)):
        root = _GF_EXP[i]
        acc = 0
        for c in cw:
            acc = _gf_mul(acc, root) ^ c
        if acc:
            return False
    return True


def rs_detached_parity(data: bytes, nsym: int = RS_NSYM_DEFAULT) -> bytes:
    k = RS_N - nsym
    return b"".join(rs_parity(data[i:i + k], nsym) for i in range(0, len(data), k))


def rs_detached_verify(data: bytes, parity: bytes, nsym: int) -> int:
    """Return the number of RS blocks with nonzero syndromes (0 means clean)."""
    k = RS_N - nsym
    bad = 0
    for bi, i in enumerate(range(0, len(data), k)):
        if not rs_syndromes_ok(data[i:i + k], parity[bi * nsym:(bi + 1) * nsym]):
            bad += 1
    return bad


# =============================================================================================
# Butterfly Phase Cartridge (.ecpl)
# =============================================================================================


@dataclass
class Plate:
    name: str
    strides: list[int]
    half_dim: int
    scale: float
    q: bytes  # i8, row-major [S, half_dim]


def plated_modules(manifest: dict) -> list[tuple[str, dict]]:
    return sorted((k, v) for k, v in manifest["modules"].items() if v.get("type") == "qlinear" and v.get("phase_theta"))


def build_ecpl(plates: list[Plate], fingerprint: bytes, meta: dict, rs_nsym: int = RS_NSYM_DEFAULT) -> bytes:
    plates = sorted(plates, key=lambda p: p.name.encode("utf-8"))
    parts = [struct.pack("<I", len(plates))]
    for p in plates:
        nb = p.name.encode("utf-8")
        if len(p.q) != len(p.strides) * p.half_dim:
            raise ValueError(f"{p.name}: q length mismatch")
        parts.append(struct.pack("<H", len(nb)) + nb + struct.pack("<B", len(p.strides)))
        parts.append(struct.pack(f"<{len(p.strides)}I", *p.strides) + struct.pack("<If", p.half_dim, p.scale))
        parts.append(p.q)
    mb = json.dumps(meta, sort_keys=True, separators=(",", ":")).encode("utf-8")
    parts.append(struct.pack("<I", len(mb)) + mb)
    raw = b"".join(parts)
    stored = zlib.compress(raw, 9)
    parity = rs_detached_parity(stored, rs_nsym) if rs_nsym else b""
    flags = ECPL_FLAG_ZLIB | (ECPL_FLAG_RS if rs_nsym else 0)
    head = struct.pack(ECPL_FMT, ECPL_MAGIC, 1, 0, flags, len(plates), len(stored), len(raw), fingerprint,
                       zlib.crc32(stored), rs_nsym, RS_N if rs_nsym else 0, len(parity), hashlib.sha256(raw).digest(),
                       0, b"\x00" * 12)
    head = head[:112] + struct.pack("<I", zlib.crc32(head[:112])) + head[116:]
    return head + stored + parity


def read_ecpl(blob: bytes) -> dict[str, Any]:
    """Parse and fully verify an .ecpl blob. Raises ValueError on any integrity failure."""
    if len(blob) < HEADER_SIZE:
        raise ValueError("ecpl shorter than header")
    (magic, vmaj, vmin, flags, count, slen, rlen, fp, crc, nsym, n, plen, rsha, hcrc, _res) = struct.unpack(
        ECPL_FMT, blob[:HEADER_SIZE])
    if magic != ECPL_MAGIC or vmaj != 1:
        raise ValueError(f"not an ECPL v1 file (magic {magic!r}, major {vmaj})")
    if zlib.crc32(blob[:112]) != hcrc:
        raise ValueError("ecpl header CRC-32 mismatch")
    if HEADER_SIZE + slen + plen != len(blob):
        raise ValueError(f"ecpl size mismatch: header says {HEADER_SIZE + slen + plen}, file is {len(blob)}")
    stored = blob[HEADER_SIZE:HEADER_SIZE + slen]
    parity = blob[HEADER_SIZE + slen:]
    if zlib.crc32(stored) != crc:
        raise ValueError("ecpl payload CRC-32 mismatch")
    rs_bad = None
    if flags & ECPL_FLAG_RS:
        if n != RS_N or not nsym:
            raise ValueError("ecpl RS parameters invalid")
        rs_bad = rs_detached_verify(stored, parity, nsym)
    raw = zlib.decompress(stored) if flags & ECPL_FLAG_ZLIB else stored
    if len(raw) != rlen or hashlib.sha256(raw).digest() != rsha:
        raise ValueError("ecpl raw payload SHA-256 mismatch")
    (pc,) = struct.unpack_from("<I", raw, 0)
    if pc != count:
        raise ValueError("ecpl plate count mismatch")
    off = 4
    plates: list[Plate] = []
    for _ in range(pc):
        (nl,) = struct.unpack_from("<H", raw, off)
        off += 2
        name = raw[off:off + nl].decode("utf-8")
        off += nl
        (s,) = struct.unpack_from("<B", raw, off)
        off += 1
        strides = list(struct.unpack_from(f"<{s}I", raw, off))
        off += 4 * s
        half, scale = struct.unpack_from("<If", raw, off)
        off += 8
        q = raw[off:off + s * half]
        off += s * half
        plates.append(Plate(name, strides, half, scale, q))
    (ml,) = struct.unpack_from("<I", raw, off)
    meta = json.loads(raw[off + 4:off + 4 + ml])
    if off + 4 + ml != len(raw):
        raise ValueError("ecpl trailing bytes after metadata")
    return {"version": f"{vmaj}.{vmin}", "flags": flags, "fingerprint": fp, "plates": plates, "meta": meta,
            "stored_nbytes": slen, "raw_nbytes": rlen, "rs_nsym": nsym, "rs_parity_nbytes": plen,
            "rs_bad_blocks": rs_bad, "file_nbytes": len(blob)}
