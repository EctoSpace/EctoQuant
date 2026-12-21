"""Show a cartridge as text: the HS-OS "visual" codec applied to a toy EctoQuant `.ecpl` file.

HS-OS (the project EctoQuant grew out of; see docs/ORIGINS.md) printed every cartridge as 2D Unicode Braille,
one glyph per byte (U+2800 + byte value), so a cartridge could travel as plain text and come back bit-exact.
This script does the same with the current `.ecpl` format, using only the standard library and the repository's
own `python/ecqformat.py`:

  1. builds a small toy cartridge (one plate of int8 Butterfly angles, bound to a made-up base fingerprint),
  2. prints it as Braille, 64 glyphs per row,
  3. reads the Braille back and checks the bytes and every `.ecpl` integrity rule,
  4. changes one glyph and shows that the CRC-32 and the Reed-Solomon syndromes both catch it,
  5. changes every 10th payload glyph and counts the Reed-Solomon blocks that report damage.

`.ecpl` stores detached RS(255, 191) parity. `ecqformat.py` uses it to detect and locate damaged 255-byte blocks;
it does not correct them. HS-OS corrected them with the third-party `reedsolo` package.

  python -B experiments/origins/braille_cartridge.py
  python -B experiments/origins/braille_cartridge.py --out toy_cartridge.braille.txt
"""

from __future__ import annotations

import argparse
import hashlib
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "python"))

import ecqformat as ef  # noqa: E402

BRAILLE_BASE = 0x2800
COLS = 64


def to_braille(data: bytes, cols: int = COLS) -> str:
    glyphs = "".join(chr(BRAILLE_BASE + b) for b in data)
    return "\n".join(glyphs[i:i + cols] for i in range(0, len(glyphs), cols))


def from_braille(text: str) -> bytes:
    out = bytearray()
    for ch in text:
        if ch in "\r\n\t ":
            continue
        code = ord(ch) - BRAILLE_BASE
        if not 0 <= code <= 255:
            raise ValueError(f"not a Braille cell: U+{ord(ch):04X}")
        out.append(code)
    return bytes(out)


def toy_cartridge() -> bytes:
    strides = [1, 2]
    half_dim = 48
    q = bytes((round(90 * math.sin(0.37 * i + 1.1 * s)) & 0xFF) for s in range(len(strides)) for i in range(half_dim))
    plate = ef.Plate("model.layers.63.mlp.down_proj", strides, half_dim, 0.001, q)
    fingerprint = hashlib.sha256(b"toy base model, not a real .ecqf").digest()
    meta = {"name": "toy-braille-demo", "skill": "none, angles are a sine pattern"}
    return ef.build_ecpl([plate], fingerprint, meta)


def split(blob: bytes) -> tuple[bytes, bytes, int]:
    info = ef.read_ecpl(blob)
    start = ef.HEADER_SIZE
    stored = blob[start:start + info["stored_nbytes"]]
    parity = blob[start + info["stored_nbytes"]:]
    return stored, parity, info["rs_nsym"]


def check(blob: bytes) -> str:
    try:
        info = ef.read_ecpl(blob)
    except ValueError as exc:
        return f"rejected: {exc}"
    return f"accepted: {len(info['plates'])} plate(s), RS bad blocks {info['rs_bad_blocks']}"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", type=Path, help="also write the Braille text to this file")
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")

    blob = toy_cartridge()
    stored, parity, nsym = split(blob)
    text = to_braille(blob)
    rows = text.splitlines()
    print(f"toy .ecpl: {len(blob)} bytes = {ef.HEADER_SIZE} header + {len(stored)} zlib payload + {len(parity)} RS parity")
    print(f"as Braille: {len(blob)} glyphs in {len(rows)} rows of up to {COLS}")
    print()
    for row in rows:
        print(row)
    print()

    back = from_braille(text)
    print(f"1. Braille back to bytes: bit-exact {back == blob}; {check(back)}")

    one = bytearray(back)
    pos = ef.HEADER_SIZE + 10
    one[pos] ^= 0x01
    s1, p1 = bytes(one[ef.HEADER_SIZE:ef.HEADER_SIZE + len(stored)]), bytes(one[ef.HEADER_SIZE + len(stored):])
    print(f"2. one glyph changed ({chr(BRAILLE_BASE + back[pos])} -> {chr(BRAILLE_BASE + one[pos])}, payload byte 10): "
          f"{check(bytes(one))}; RS blocks with nonzero syndromes {ef.rs_detached_verify(s1, p1, nsym)} of "
          f"{math.ceil(len(stored) / (ef.RS_N - nsym))}")

    ten = bytearray(back)
    hits = 0
    for i in range(ef.HEADER_SIZE, ef.HEADER_SIZE + len(stored), 10):
        ten[i] ^= 0xFF
        hits += 1
    s10, p10 = bytes(ten[ef.HEADER_SIZE:ef.HEADER_SIZE + len(stored)]), bytes(ten[ef.HEADER_SIZE + len(stored):])
    print(f"3. every 10th payload glyph changed ({hits} glyphs): {check(bytes(ten))}; RS blocks with nonzero syndromes "
          f"{ef.rs_detached_verify(s10, p10, nsym)} of {math.ceil(len(stored) / (ef.RS_N - nsym))}")

    if args.out:
        args.out.write_text(text + "\n", encoding="utf-8")
        print(f"wrote {args.out.name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
