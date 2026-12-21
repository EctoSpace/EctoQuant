#!/usr/bin/env python3
"""Prepare a folder of photos of one person for adapter training: drop near-duplicates, crop a square around the
largest detected face (head and shoulders), resize, and write a contact sheet for review.

Private data stays in the given folder: nothing is written into the repository.

  python3 -B experiments/image_cartridge/prepare.py --root PATH/Cartridge-Test [--size 1024] [--holdout 3]

Writes ROOT/work/crops/*.png, ROOT/work/prepare.json (kept, dropped duplicates, crop boxes, held-out files) and
ROOT/work/crops_contact.jpg.
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps


def dhash(im: Image.Image, n: int = 16) -> np.ndarray:
    g = np.asarray(im.convert("L").resize((n + 1, n), Image.LANCZOS), dtype=np.float32)
    return (g[:, 1:] > g[:, :-1]).flatten()


def faces(im: Image.Image) -> list[tuple[int, int, int, int]]:
    import cv2

    a = np.asarray(im.convert("L"))
    scale = 1024 / max(a.shape)
    small = cv2.resize(a, None, fx=scale, fy=scale) if scale < 1 else a
    s = 1 / scale if scale < 1 else 1.0
    out = []
    for name in ("haarcascade_frontalface_default.xml", "haarcascade_profileface.xml"):
        det = cv2.CascadeClassifier(cv2.data.haarcascades + name)
        for flip in (False, True) if "profile" in name else (False,):
            img = small[:, ::-1] if flip else small
            for x, y, w, h in det.detectMultiScale(np.ascontiguousarray(img), scaleFactor=1.1, minNeighbors=6, minSize=(60, 60)):
                if flip:
                    x = img.shape[1] - x - w
                out.append((int(x * s), int(y * s), int(w * s), int(h * s)))
    return out


def square_crop(im: Image.Image, face: tuple[int, int, int, int] | None, factor: float) -> tuple[int, int, int, int]:
    W, H = im.size
    if face is None:  # no face found: largest square from the top centre (portraits)
        side = min(W, H)
        x0 = (W - side) // 2
        return x0, 0, x0 + side, side
    x, y, w, h = face
    side = int(min(max(w, h) * factor, W, H))
    cx, cy = x + w / 2, y + h * 0.9  # centre a little below the face so shoulders are included
    x0 = int(min(max(cx - side / 2, 0), W - side))
    y0 = int(min(max(cy - side / 2, 0), H - side))
    return x0, y0, x0 + side, y0 + side


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--size", type=int, default=1024)
    ap.add_argument("--factor", type=float, default=2.8, help="crop side as a multiple of the face size")
    ap.add_argument("--dup-bits", type=int, default=24, help="max differing dhash bits (of 256) for a duplicate")
    ap.add_argument("--holdout", type=int, default=3)
    ap.add_argument("--override", type=Path, help="JSON {file: [x0, y0, x1, y1] or 'drop'} to fix individual crops")
    a = ap.parse_args()
    src, work = a.root / "images", a.root / "work"
    out = work / "crops"
    out.mkdir(parents=True, exist_ok=True)
    over = json.loads(a.override.read_text()) if a.override else {}
    files = sorted(p for p in src.iterdir() if p.suffix.lower() in (".jpg", ".jpeg", ".png") and not p.name.startswith("."))
    ims = {p.name: ImageOps.exif_transpose(Image.open(p)).convert("RGB") for p in files}
    hashes = {k: dhash(v) for k, v in ims.items()}
    # keep the larger file of every near-duplicate pair
    order = sorted(ims, key=lambda k: -ims[k].size[0] * ims[k].size[1])
    kept, dropped = [], {}
    for k in order:
        twin = next((j for j in kept if int((hashes[k] != hashes[j]).sum()) <= a.dup_bits), None)
        if twin:
            dropped[k] = twin
        else:
            kept.append(k)
    kept = sorted(k for k in kept if over.get(k) != "drop")
    rec = {"kept": [], "dropped_duplicates": dropped, "dropped_by_override": sorted(k for k, v in over.items() if v == "drop")}
    for k in kept:
        im = ims[k]
        fs = faces(im)
        face = max(fs, key=lambda f: f[2] * f[3]) if fs else None
        box = tuple(over[k]) if isinstance(over.get(k), list) else square_crop(im, face, a.factor)
        crop = im.crop(box).resize((a.size, a.size), Image.LANCZOS)
        name = Path(k).stem.replace(" ", "_") + ".png"
        crop.save(out / name)
        rec["kept"].append({"file": k, "crop": name, "box": box, "faces_found": len(fs), "source_size": im.size,
                            "upscaled": box[2] - box[0] < a.size})
    rng = random.Random(1204)
    rec["holdout"] = sorted(rng.sample([r["crop"] for r in rec["kept"]], a.holdout)) if a.holdout else []
    (work / "prepare.json").write_text(json.dumps(rec, indent=1))
    T = 160
    sheet = Image.new("RGB", (T * 8, T * ((len(rec["kept"]) + 7) // 8)), "white")
    for i, r in enumerate(rec["kept"]):
        t = Image.open(out / r["crop"]).resize((T, T))
        sheet.paste(t, ((i % 8) * T, (i // 8) * T))
    sheet.save(work / "crops_contact.jpg", quality=85)
    print(f"kept {len(rec['kept'])}, duplicates dropped {len(dropped)}: {dropped}")
    print(f"no face found: {[r['file'] for r in rec['kept'] if not r['faces_found']]}")
    print(f"upscaled (source smaller than {a.size}px crop): {[r['file'] for r in rec['kept'] if r['upscaled']]}")
    print(f"held out: {rec['holdout']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
