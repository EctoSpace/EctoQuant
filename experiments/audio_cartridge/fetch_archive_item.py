#!/usr/bin/env python3
"""Download the original audio files of one archive.org item and write a licence manifest.

Only items whose licence URL is in --allow-licence are fetched (default: CC0 and the Public Domain Mark). Every file
is checked against the md5 the archive publishes, then hashed with sha256. The manifest records per file: source URL,
item licence URL, uploader, size, md5 and sha256, plus why any audio file was left out. Files are written to --out,
which must be a private folder outside every git repository. Nothing is uploaded anywhere.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import time
import urllib.parse
import urllib.request
from pathlib import Path

UA = "generic-research-client/1.0"
AUDIO_FORMATS = {"Apple Lossless Audio", "Flac", "VBR MP3", "MP3", "WAVE", "24bit Flac", "Ogg Vorbis"}
DEFAULT_ALLOW = ["creativecommons.org/publicdomain/zero/1.0", "creativecommons.org/publicdomain/mark/1.0"]


def get(url: str, retries: int = 4) -> bytes:
    for i in range(retries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": UA})
            with urllib.request.urlopen(req, timeout=120) as r:
                return r.read()
        except Exception as e:  # network hiccups: back off and retry
            if i == retries - 1:
                raise
            print(f"[WARN] {e}; retry {i + 1}", flush=True)
            time.sleep(5 * (i + 1))
    raise RuntimeError("unreachable")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--item", required=True, help="archive.org identifier")
    ap.add_argument("--out", required=True, help="private folder for the audio and manifest.json")
    ap.add_argument("--exclude", action="append", default=[], help="regex on the file name; repeatable; give a reason after '::'")
    ap.add_argument("--allow-licence", action="append", default=None, help="licence URL substring that is accepted")
    ap.add_argument("--originals-only", action="store_true", help="fetch only files the archive marks as original")
    a = ap.parse_args()

    allow = a.allow_licence or DEFAULT_ALLOW
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    meta = json.loads(get(f"https://archive.org/metadata/{urllib.parse.quote(a.item)}"))
    md = meta["metadata"]
    lic = str(md.get("licenseurl", ""))
    if not any(s in lic for s in allow):
        print(f"[FAIL] item licence {lic!r} is not in the allowed list", file=sys.stderr)
        return 2
    rules = []
    for e in a.exclude:
        pat, _, why = e.partition("::")
        rules.append((re.compile(pat), why or "excluded"))

    files, skipped = [], []
    for f in meta["files"]:
        if f.get("format") not in AUDIO_FORMATS:
            continue
        if a.originals_only and f.get("source") != "original":
            continue
        why = next((w for r, w in rules if r.search(f["name"])), None)
        if why:
            skipped.append({"name": f["name"], "reason": why})
            continue
        files.append(f)

    rows = []
    for i, f in enumerate(sorted(files, key=lambda f: f["name"]), 1):
        url = f"https://archive.org/download/{urllib.parse.quote(a.item)}/{urllib.parse.quote(f['name'])}"
        # Windows-safe local name: a ':' would otherwise write the data into an NTFS alternate stream
        # of an empty file, which a folder listing never shows.
        dst = out / re.sub(r'[<>:"/\\|?*]', "_", f["name"])
        if not (dst.exists() and dst.stat().st_size == int(f.get("size", -1))):
            data = get(url)
            dst.write_bytes(data)
        data = dst.read_bytes()
        md5 = hashlib.md5(data).hexdigest()
        if f.get("md5") and md5 != f["md5"]:
            print(f"[FAIL] md5 mismatch for {f['name']}", file=sys.stderr)
            return 3
        rows.append({"file": dst.name, "archive_name": f["name"], "source_url": url, "format": f.get("format"), "bytes": len(data),
                     "md5_archive_verified": md5, "sha256": hashlib.sha256(data).hexdigest(),
                     "length": f.get("length"), "licence_url": lic})
        print(f"[{i}/{len(files)}] {f['name']} {len(data)} B", flush=True)

    manifest = {"item": a.item, "item_url": f"https://archive.org/details/{a.item}", "title": md.get("title"),
                "creator": md.get("creator"), "uploader": md.get("uploader"), "licence_url": lic,
                "licence_scope": "item level: the archive.org item carries this licence for all its files",
                "fetched_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "files": rows, "excluded": skipped}
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"[DONE] {len(rows)} files, {len(skipped)} excluded, manifest.json written")
    return 0


if __name__ == "__main__":
    sys.exit(main())
