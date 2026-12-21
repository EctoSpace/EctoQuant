#!/usr/bin/env python3
"""Square crops and captions for an object or style subject (no faces), in the layout train.py reads.

  sheet  numbered contact sheet of every source image, to check by eye (figures, frames, damage)
  build  centre square crops at --res, a fixed holdout, captions.json and prepare.json under <root>/work

  python prepare_square.py sheet --src <root>/source --out <root>/contact_sheet.jpg
  python prepare_square.py build --src <root>/source --root <root> --caption "pdflowerx, a flower still life oil painting" --drop KMS1,KMS2

The source folder needs manifest.json (fetch_smk.py or fetch_nga.py); dropped items and the reason stay in prepare.json.
"""
import argparse
import json
import random
from pathlib import Path

from PIL import Image, ImageDraw


def short_side(f):
    return min(f["size"]) if "size" in f else min(f["width"], f["height"])


def load_manifest(src):
    return json.loads((Path(src) / "manifest.json").read_text(encoding="utf-8"))["files"]


def cmd_sheet(a):
    files = load_manifest(a.src)
    T, cols = 256, 10
    rows = (len(files) + cols - 1) // cols
    sheet = Image.new("RGB", (cols * T, rows * T), "white")
    d = ImageDraw.Draw(sheet)
    for k, f in enumerate(files):
        im = Image.open(Path(a.src) / f["file"]).convert("RGB")
        im.thumbnail((T - 4, T - 20))
        x, y = (k % cols) * T, (k // cols) * T
        sheet.paste(im, (x + 2, y + 18))
        d.text((x + 4, y + 2), f"{k} {f['object_number']}", fill="black")
    sheet.save(a.out, quality=85)
    print(f"[DONE] {len(files)} images -> {a.out}")


def square(im, res):
    w, h = im.size
    s = min(w, h)
    left, top = (w - s) // 2, (h - s) // 2
    return im.crop((left, top, left + s, top + s)).resize((res, res), Image.LANCZOS)


def cmd_build(a):
    files = load_manifest(a.src)
    drop = {x.strip() for x in a.drop.split(",") if x.strip()}
    keep = [f for f in files if f["object_number"] not in drop and short_side(f) >= a.min_side]
    rng = random.Random(a.seed)
    rng.shuffle(keep)
    need = a.train + a.holdout
    if len(keep) < need:
        raise SystemExit(f"only {len(keep)} usable images, need {need}")
    keep = keep[:need]
    work = Path(a.root) / "work"
    (work / "crops").mkdir(parents=True, exist_ok=True)
    kept, caps = [], {}
    for f in keep:
        name = Path(f["file"]).stem + ".png"
        square(Image.open(Path(a.src) / f["file"]).convert("RGB"), a.res).save(work / "crops" / name)
        kept.append({"crop": name, "object_number": f["object_number"], "title": f["title"], "sha256_source": f["sha256"]})
        caps[name] = a.caption
    holdout = [r["crop"] for r in kept[a.train:]]
    dropped = [{"object_number": f["object_number"], "title": f["title"],
                "reason": "dropped by eye (contact sheet)" if f["object_number"] in drop else "smaller than --min-side"}
               for f in files if f["object_number"] in drop or short_side(f) < a.min_side]
    (work / "prepare.json").write_text(json.dumps({"kept": kept, "holdout": holdout, "dropped": dropped, "seed": a.seed,
                                                    "res": a.res, "crop": "centre square"}, indent=1, ensure_ascii=False), encoding="utf-8")
    (work / "captions.json").write_text(json.dumps(caps, indent=1), encoding="utf-8")
    print(f"[DONE] {a.train} train + {a.holdout} holdout crops at {a.res}px, {len(dropped)} dropped")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=("sheet", "build"))
    ap.add_argument("--src", required=True)
    ap.add_argument("--out", default="")
    ap.add_argument("--root", default="")
    ap.add_argument("--caption", default="")
    ap.add_argument("--drop", default="", help="comma separated object numbers to leave out")
    ap.add_argument("--train", type=int, default=34)
    ap.add_argument("--holdout", type=int, default=3)
    ap.add_argument("--res", type=int, default=1024)
    ap.add_argument("--min-side", type=int, default=1024)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    if a.cmd == "build" and not (a.root and a.caption):
        raise SystemExit("build needs --root and --caption")
    if a.cmd == "sheet" and not a.out:
        raise SystemExit("sheet needs --out")
    (cmd_sheet if a.cmd == "sheet" else cmd_build)(a)


if __name__ == "__main__":
    main()
