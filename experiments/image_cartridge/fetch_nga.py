"""Fetch open-access (CC0) paintings from the National Gallery of Art open data release.

Reads objects.csv and published_images.csv from a local copy of the NGA opendata repository
(github.com/NationalGalleryOfArt/opendata, data/), selects primary open-access images of
paintings by title include/exclude regexes and a year range, downloads each through the NGA
IIIF server and writes a per-file manifest (source URL, object page, licence, sha256).

NGA open-access images are released under CC0 1.0.

Example (one line):
  python -I fetch_nga.py --meta DIR_WITH_CSVS --out OUT_DIR --year-min 1590 --year-max 1800 --dry-run
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import re
import sys
import time
import urllib.request
from pathlib import Path

from PIL import Image

UA = "generic-research-client/1.0"
LICENCE = "CC0 1.0 Universal (NGA Open Access)"
LICENCE_URL = "https://creativecommons.org/publicdomain/zero/1.0/"
INCLUDE = r"still life|flower|bouquet|vase|fruit|tulip|rose|peon|grapes|peaches|asparagus|jug|cup"
# No people, no religious or mythological figures, no rooms or landscapes.
EXCLUDE = (r"madonna|virgin|saint|christ|holy|portrait|woman|girl|boy|lady|child|putt|cupid|bust|"
           r"figure|interior|landscape|garland|cartouche|vendor|seller|\bman\b|kitchen|market|skull|vanitas|"
           r"monkey|cat\b|dog")


def get(url: str, tries: int = 4) -> bytes:
    for k in range(tries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": UA})
            with urllib.request.urlopen(req, timeout=120) as r:
                return r.read()
        except Exception as e:  # noqa: BLE001
            print(f"  retry after {e}", flush=True)
            time.sleep(10 * (k + 1))
    raise RuntimeError(f"failed: {url}")


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--meta", required=True, help="folder holding objects.csv and published_images.csv")
    p.add_argument("--out", required=True)
    p.add_argument("--include", default=INCLUDE)
    p.add_argument("--exclude", default=EXCLUDE)
    p.add_argument("--year-min", type=int, default=1590)
    p.add_argument("--year-max", type=int, default=1800)
    p.add_argument("--min-side", type=int, default=1024)
    p.add_argument("--size", type=int, default=1920, help="longest side requested from IIIF")
    p.add_argument("--dry-run", action="store_true")
    a = p.parse_args()

    csv.field_size_limit(10**9)
    meta = Path(a.meta)
    objs = {r["objectid"]: r for r in csv.DictReader(open(meta / "objects.csv", encoding="utf-8"))}
    inc, exc = re.compile(a.include, re.I), re.compile(a.exclude, re.I)
    hits = []
    for r in csv.DictReader(open(meta / "published_images.csv", encoding="utf-8")):
        if r["viewtype"] != "primary" or r["openaccess"] != "1":
            continue
        o = objs.get(r["depictstmsobjectid"])
        if not o or o["classification"] != "Painting":
            continue
        year = int(o["beginyear"] or 0)
        if not (a.year_min <= year < a.year_max) or not inc.search(o["title"]) or exc.search(o["title"]):
            continue
        if min(int(r["width"] or 0), int(r["height"] or 0)) < a.min_side:
            continue
        hits.append((o, r))
    hits.sort(key=lambda h: (int(h[0]["beginyear"]), h[0]["objectid"]))
    print(f"[INFO] {len(hits)} candidates", flush=True)
    if a.dry_run:
        for o, r in hits:
            print(f"  {o['objectid']} {o['beginyear']} {o['title'][:60]} | {o['attribution'][:35]}")
        return 0

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for i, (o, r) in enumerate(hits):
        url = f"{r['iiifurl']}/full/!{a.size},{a.size}/0/default.jpg"
        data = get(url)
        w, h = Image.open(io.BytesIO(data)).size
        if min(w, h) < a.min_side:
            print(f"  skip {o['objectid']}: scaled short side {min(w, h)}", flush=True)
            continue
        fname = f"n{len(rows):03d}.jpg"
        (out / fname).write_bytes(data)
        rows.append({"file": fname, "object_number": o["objectid"], "accession": o["accessionnum"],
                     "title": o["title"], "artist": o["attribution"], "date": o["displaydate"],
                     "credit": o["creditline"], "object_page": f"https://www.nga.gov/collection/art-object-page.{o['objectid']}.html",
                     "image_url": url, "licence": LICENCE, "licence_url": LICENCE_URL, "size": [w, h],
                     "bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()})
        print(f"[{i + 1}/{len(hits)}] {fname} {w}x{h} {o['title'][:50]}", flush=True)
        time.sleep(1)
    manifest = {"source": "National Gallery of Art open data (github.com/NationalGalleryOfArt/opendata)",
                "licence": LICENCE, "licence_url": LICENCE_URL, "include": a.include, "exclude": a.exclude,
                "years": [a.year_min, a.year_max], "files": rows}
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"[DONE] {len(rows)} files, manifest written", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
