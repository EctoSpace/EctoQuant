#!/usr/bin/env python3
"""Download public-domain paintings from the SMK (National Gallery of Denmark) open API, with a licence manifest.

An item is taken only if the API marks it public_domain, its rights URL is the Public Domain Mark 1.0 or CC0 1.0,
it has an image, and one of its object names matches --object-name. Each image is a IIIF derivative of the museum's
cropped (frameless) master, at most --size px on the long side. Titles are filtered with --include and --exclude
regexes (for example to keep people out); a contact sheet check by eye still follows.

  python fetch_smk.py --keys flowers --out <private folder>/source

The manifest (manifest.json in --out) records per file: object number, title, artist, dates, object page, rights URL,
the exact image URL fetched, bytes, pixel size and sha256. Nothing is written into the repository.
"""
import argparse
import hashlib
import io
import json
import re
import time
import urllib.parse
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

API = "https://api.smk.dk/api/v1/art/search/"
ALLOWED_RIGHTS = {
    "https://creativecommons.org/publicdomain/mark/1.0/",
    "https://creativecommons.org/publicdomain/zero/1.0/",
}
UA = {"User-Agent": "generic-research-client/1.0"}


def get(url, tries=4):
    for k in range(tries):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=120) as r:
                return r.read()
        except Exception as e:  # network hiccup: back off and retry
            if k == tries - 1:
                raise
            print(f"  retry after {e}", flush=True)
            time.sleep(5 * (k + 1))


def search(keys, rows=20):
    filters = "[has_image:true],[public_domain:true]"
    offset = 0
    while True:
        # The API stalls when the filter's ':' and ',' are percent-encoded, so only the brackets are escaped.
        q = urllib.parse.urlencode({"keys": keys, "offset": offset, "rows": rows, "lang": "en"})
        q += "&filters=" + urllib.parse.quote(filters, safe=":,")
        d = json.loads(get(f"{API}?{q}"))
        items = d.get("items") or []
        yield from items
        offset += len(items)
        if not items or offset >= d.get("found", 0):
            return


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--keys", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--object-name", default="Painting")
    ap.add_argument("--include", default=r"flower|bouquet|vase", help="title regex an item must match (case ignored)")
    ap.add_argument("--exclude", default=r"madonna|virgin|saint|christ|holy|portrait|woman|women|girl|boy|man\b|men\b|lady|"
                                         r"child|putt|cupid|bust|figure|interior|landscape",
                    help="title regex that rejects an item (case ignored)")
    ap.add_argument("--size", type=int, default=2048)
    ap.add_argument("--max", type=int, default=150)
    a = ap.parse_args()

    from PIL import Image

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    inc, exc = re.compile(a.include, re.I), re.compile(a.exclude, re.I)
    files, skipped = [], []
    seen = set()
    for it in search(a.keys):
        num = it.get("object_number") or ""
        title = ((it.get("titles") or [{}])[0].get("title") or "").strip()
        names = [o.get("name", "") for o in it.get("object_names") or []]
        why = None
        if num in seen:
            continue
        seen.add(num)
        if it.get("public_domain") is not True:
            why = "not public_domain"
        elif it.get("rights") not in ALLOWED_RIGHTS:
            why = f"rights {it.get('rights')}"
        elif a.object_name not in names:
            why = f"object names {names}"
        elif not it.get("image_iiif_id"):
            why = "no IIIF image"
        elif not inc.search(title):
            why = "title not included"
        elif exc.search(title):
            why = "title excluded"
        if why:
            skipped.append({"object_number": num, "title": title, "reason": why})
            continue
        url = f"{it['image_iiif_id']}/full/!{a.size},{a.size}/0/default.jpg"
        fname = re.sub(r"[^A-Za-z0-9_.-]", "_", num) + ".jpg"
        dest = out / fname
        data = dest.read_bytes() if dest.exists() else get(url)
        if not dest.exists():
            dest.write_bytes(data)
        w, h = Image.open(io.BytesIO(data)).size
        prod = it.get("production") or [{}]
        files.append({
            "file": fname, "object_number": num, "title": title,
            "artist": prod[0].get("creator") or prod[0].get("name") or "",
            "dates": [p.get("period") for p in it.get("production_date") or []],
            "object_page": it.get("frontend_url"), "licence_url": it.get("rights"), "image_url": url,
            "bytes": len(data), "width": w, "height": h, "sha256": hashlib.sha256(data).hexdigest(),
        })
        print(f"[{len(files)}] {num} {title[:60]} {w}x{h}", flush=True)
        if len(files) >= a.max:
            break
    man = {
        "source": "SMK, Statens Museum for Kunst open API (api.smk.dk)", "query": a.keys,
        "rule": "public_domain true, rights PD Mark 1.0 or CC0 1.0, object name " + a.object_name,
        "include": a.include, "exclude": a.exclude, "fetched_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "files": files, "skipped": skipped,
    }
    (out / "manifest.json").write_text(json.dumps(man, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"[DONE] {len(files)} files, {len(skipped)} skipped, manifest.json written")


if __name__ == "__main__":
    main()
