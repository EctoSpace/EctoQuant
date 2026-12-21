#!/usr/bin/env python3
"""Download public-domain or CC0 images from Wikimedia Commons categories, with a per-file licence manifest.

A file is taken only if its Commons licence metadata (extmetadata License) is "pd" or "cc0", it is a JPEG or PNG,
its short side is at least --min-side, and its title passes --exclude. Each image is fetched as Commons' scaled copy
of at most --width px (or the original when it is smaller). A contact sheet check by eye still follows.

  python fetch_commons.py --category "17th-century still-life paintings of flowers in vases" --out <private folder>/source

manifest.json in --out records per file: Commons file page, licence short name and code, artist and credit lines as
Commons gives them, the exact URL fetched, bytes, pixel size, sha256, and the sha1 Commons lists for the original.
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

API = "https://commons.wikimedia.org/w/api.php"
UA = {"User-Agent": "generic-research-client/1.0"}
ALLOWED = {"pd", "cc0"}


def get(url, tries=4):
    for k in range(tries):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=90) as r:
                return r.read()
        except Exception as e:
            if k == tries - 1:
                raise
            print(f"  retry after {e}", flush=True)
            time.sleep(30 * (k + 1))


def strip_html(s):
    return re.sub(r"\s+", " ", re.sub(r"<[^>]+>", "", s or "")).strip()


def members(category, width):
    cont = {}
    while True:
        q = {"action": "query", "format": "json", "generator": "categorymembers", "gcmtitle": "Category:" + category,
             "gcmtype": "file", "gcmlimit": 50, "prop": "imageinfo", "iiprop": "url|size|sha1|mime|extmetadata",
             "iiurlwidth": width, "iiextmetadatafilter": "LicenseShortName|License|Artist|Credit|ObjectName|DateTimeOriginal"}
        q.update(cont)
        d = json.loads(get(API + "?" + urllib.parse.urlencode(q)))
        yield from (d.get("query", {}).get("pages", {}) or {}).values()
        if "continue" not in d:
            return
        cont = d["continue"]
        time.sleep(1)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--category", action="append", required=True, help="Commons category name, without 'Category:'")
    ap.add_argument("--out", required=True)
    ap.add_argument("--width", type=int, default=1920, help="a Commons standard thumbnail width (w.wiki/GHai)")
    ap.add_argument("--min-side", type=int, default=1024)
    ap.add_argument("--exclude", default=r"madonna|virgin|saint|christ|holy|portrait|woman|girl|boy|lady|child|putt|cupid|"
                                         r"bust|figure|interior|landscape|garland|cartouche",
                    help="title regex that rejects a file (case ignored)")
    ap.add_argument("--max", type=int, default=150)
    a = ap.parse_args()

    from PIL import Image

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    exc = re.compile(a.exclude, re.I)
    files, skipped, seen = [], [], set()
    for cat in a.category:
        for pg in members(cat, a.width):
            title = pg.get("title", "")
            if title in seen:
                continue
            seen.add(title)
            ii = (pg.get("imageinfo") or [{}])[0]
            em = ii.get("extmetadata") or {}
            lic = (em.get("License") or {}).get("value", "")
            why = None
            if lic not in ALLOWED:
                why = f"licence {lic or 'missing'} ({(em.get('LicenseShortName') or {}).get('value', '')})"
            elif ii.get("mime") not in ("image/jpeg", "image/png"):
                why = f"mime {ii.get('mime')}"
            elif min(ii.get("width", 0), ii.get("height", 0)) < a.min_side:
                why = f"short side {min(ii.get('width', 0), ii.get('height', 0))}"
            elif exc.search(title):
                why = "title excluded"
            if why:
                skipped.append({"title": title, "reason": why})
                continue
            url = ii.get("thumburl") or ii["url"]
            fname = f"c{len(files):03d}.jpg" if ii.get("mime") == "image/jpeg" else f"c{len(files):03d}.png"
            data = get(url)
            w, h = Image.open(io.BytesIO(data)).size
            if min(w, h) < a.min_side:  # the scaled copy can fall below the limit for wide images
                skipped.append({"title": title, "reason": f"scaled short side {min(w, h)}"})
                continue
            (out / fname).write_bytes(data)
            files.append({
                "file": fname, "object_number": Path(fname).stem, "title": title.removeprefix("File:"),
                "file_page": ii.get("descriptionurl"), "licence": (em.get("LicenseShortName") or {}).get("value"),
                "licence_code": lic, "artist": strip_html((em.get("Artist") or {}).get("value")),
                "credit": strip_html((em.get("Credit") or {}).get("value"))[:300],
                "date": strip_html((em.get("DateTimeOriginal") or {}).get("value"))[:80],
                "category": cat, "image_url": url, "bytes": len(data), "width": w, "height": h,
                "sha256": hashlib.sha256(data).hexdigest(), "original_sha1_commons": ii.get("sha1"),
            })
            print(f"[{len(files)}] {title[:70]} {w}x{h}", flush=True)
            time.sleep(2)
            if len(files) >= a.max:
                break
        if len(files) >= a.max:
            break
    man = {"source": "Wikimedia Commons", "categories": a.category, "rule": "extmetadata License in {pd, cc0}, short side >= "
           f"{a.min_side}, title not matching the exclude regex", "exclude": a.exclude,
           "fetched_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"), "files": files, "skipped": skipped}
    (out / "manifest.json").write_text(json.dumps(man, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"[DONE] {len(files)} files, {len(skipped)} skipped, manifest.json written")


if __name__ == "__main__":
    main()
