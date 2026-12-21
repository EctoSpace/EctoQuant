"""EctoQuant v3 container (.ecqf, version 3) for models that are not HS-OS v3 exports (first user: Qwen4-35B-A3B).

Layout
  0      128-byte header (little endian): magic b"ECQF", u16 version = 3, u16 flags, u32 reserved,
         u64 manifest_offset, u64 manifest_nbytes, u64 data_offset, u64 file_size, 32-byte SHA-256 of the manifest,
         zero padding to 128 bytes
  16384  tensor data, every tensor starting on a 16 KiB boundary (page aligned, so readers can memory-map tensors)
  end    JSON manifest (UTF-8): {"format", "model", "config", "recipe", "provenance", "tensors"}

Every tensors entry: {"dtype": "u32"|"bf16"|"f32"|"i64"|"u8", "shape": [...], "offset": absolute byte offset,
"nbytes": n, "sha256": hex}. Quantized weights are stored as three entries NAME.q (u32, packed), NAME.scales and
NAME.biases (bf16), with recipe["quantized"][NAME] = {"bits", "group"}: value = q * scale + bias per group
(MLX affine layout, so MLX quantized kernels read the bytes as they are).
"""

from __future__ import annotations

import hashlib
import json
import struct
from pathlib import Path

import numpy as np

MAGIC = b"ECQF"
VERSION = 3
HDR = "<4sHHIQQQQ32s"
HDR_SIZE = 128
ALIGN = 16384
NP = {"u32": np.uint32, "bf16": np.uint16, "f32": np.float32, "i64": np.int64, "u8": np.uint8, "f16": np.float16}
assert struct.calcsize(HDR) <= HDR_SIZE


class Writer:
    def __init__(self, path: Path):
        self.path = Path(path)
        self.f = open(self.path, "wb")
        self.f.write(b"\0" * ALIGN)
        self.tensors: dict[str, dict] = {}

    def add(self, name: str, arr: np.ndarray, dtype: str):
        assert name not in self.tensors, name
        arr = np.ascontiguousarray(arr)
        assert arr.dtype == NP[dtype], (name, arr.dtype, dtype)
        pos = self.f.tell()
        pad = (-pos) % ALIGN
        self.f.write(b"\0" * pad)
        off = pos + pad
        buf = memoryview(arr).cast("B")
        self.f.write(buf)
        self.tensors[name] = {"dtype": dtype, "shape": list(arr.shape), "offset": off, "nbytes": arr.nbytes,
                              "sha256": hashlib.sha256(buf).hexdigest()}

    def begin(self, name: str, dtype: str, shape):
        pos = self.f.tell()
        pad = (-pos) % ALIGN
        self.f.write(b"\0" * pad)
        self._stream = (name, dtype, list(shape), pos + pad, hashlib.sha256(), 0)

    def write(self, arr: np.ndarray):
        name, dtype, shape, off, h, n = self._stream
        arr = np.ascontiguousarray(arr)
        assert arr.dtype == NP[dtype]
        buf = memoryview(arr).cast("B")
        self.f.write(buf)
        h.update(buf)
        self._stream = (name, dtype, shape, off, h, n + arr.nbytes)

    def end(self):
        name, dtype, shape, off, h, n = self._stream
        assert n == int(np.prod(shape)) * np.dtype(NP[dtype]).itemsize, (name, n, shape)
        self.tensors[name] = {"dtype": dtype, "shape": shape, "offset": off, "nbytes": n, "sha256": h.hexdigest()}
        self._stream = None

    def close(self, manifest: dict):
        manifest = dict(manifest, tensors=self.tensors)
        blob = json.dumps(manifest, indent=0, sort_keys=True).encode()
        pos = self.f.tell()
        pad = (-pos) % ALIGN
        self.f.write(b"\0" * pad)
        moff = pos + pad
        self.f.write(blob)
        size = self.f.tell()
        hdr = struct.pack(HDR, MAGIC, VERSION, 0, 0, moff, len(blob), ALIGN, size, hashlib.sha256(blob).digest())
        self.f.seek(0)
        self.f.write(hdr.ljust(HDR_SIZE, b"\0"))
        self.f.close()


SIDECAR_REQUIRED = ("tokenizer.json", "chat_template.jinja", "generation_config.json")


def verify_sidecars(manifest: dict, side: Path, required=SIDECAR_REQUIRED) -> dict[str, str]:
    """Check the files in the sidecar folder against manifest["provenance"]["sidecar_sha256"]. Every name in
    `required` must be pinned, present and matching; every other pinned file that is present must match. Raises
    ValueError otherwise (fails closed). Returns the pins checked."""
    side = Path(side)
    pins = (manifest.get("provenance") or {}).get("sidecar_sha256") or {}
    for name in required:
        if name not in pins:
            raise ValueError(f"sidecar {name} is not pinned by the model (provenance.sidecar_sha256)")
        if not (side / name).is_file():
            raise ValueError(f"missing required sidecar {side / name}")
    for name, want in pins.items():
        p = side / name
        if p.is_file():
            got = hashlib.sha256(p.read_bytes()).hexdigest()
            if got != want:
                raise ValueError(f"sidecar {p} does not match the hash pinned in the model "
                                 f"(sha256 {got[:16]}..., pinned {want[:16]}...); refusing to use an altered file")
    return dict(pins)


class Reader:
    def __init__(self, path: Path):
        self.path = Path(path)
        with open(self.path, "rb") as f:
            magic, ver, flags, _, moff, mlen, doff, size, msha = struct.unpack(HDR, f.read(struct.calcsize(HDR)))
            if magic != MAGIC or ver != VERSION:
                raise ValueError(f"{path}: not an EctoQuant v3 file (magic {magic!r}, version {ver})")
            if self.path.stat().st_size != size:
                raise ValueError(f"{path}: size {self.path.stat().st_size} != header {size} (truncated copy?)")
            f.seek(moff)
            blob = f.read(mlen)
        if hashlib.sha256(blob).digest() != msha:
            raise ValueError(f"{path}: manifest checksum mismatch")
        self.manifest = json.loads(blob)
        self.tensors = self.manifest["tensors"]
        self.mm = np.memmap(self.path, dtype=np.uint8, mode="r")

    def array(self, name: str) -> np.ndarray:
        t = self.tensors[name]
        raw = self.mm[t["offset"]: t["offset"] + t["nbytes"]]
        return raw.view(NP[t["dtype"]]).reshape(t["shape"])

    def verify(self, names=None) -> int:
        bad = 0
        for n in names or self.tensors:
            t = self.tensors[n]
            if hashlib.sha256(self.mm[t["offset"]: t["offset"] + t["nbytes"]]).hexdigest() != t["sha256"]:
                bad += 1
        return bad
