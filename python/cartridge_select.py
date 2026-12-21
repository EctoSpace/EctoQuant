"""Which cartridges to use: names, the cartridge library, and the Revolver's per-folder choice. Standard library only,
shared by python/revolver.py (Qwen3.8-27B, native runner) and the ectoquant command (Qwen4-35B-A3B, MLX).

A folder's cartridges, first match wins:
  1. a one-line .ectoquant file in the folder or a parent folder (up to the git root), naming cartridges joined by +,
     for example:  project_py + strict_style   (or base for none; text after # is a comment)
  2. the folder's git remote: library cartridges whose metadata names that repository (meta "repo": "owner/name")
  3. none: the base model
A name is looked up as NAME.ecpl next to the .ectoquant file, then in the library: the folders in
ECTOQUANT_CARTRIDGES, models/cartridges/<model file name>/ and models/cartridges/. A path ending in .ecpl is used as
given. Only cartridges made for the loaded model (same fingerprint) are picked from the library by repository.
"""

from __future__ import annotations

import configparser
import json
import os
import re
import struct
import sys
import zlib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))
LIBRARY = ROOT / "models" / "cartridges"
MARKER = ".ectoquant"


def library_dirs(model_key: str | None = None) -> list[Path]:
    extra = [Path(p).expanduser() for p in os.environ.get("ECTOQUANT_CARTRIDGES", "").split(os.pathsep) if p]
    return extra + ([LIBRARY / model_key] if model_key else []) + [LIBRARY]


def parse_line(text: str) -> list[str]:
    """The cartridge names on the first non-empty line ([] for base)."""
    for line in text.splitlines():
        line = line.split("#", 1)[0].strip()
        if not line:
            continue
        names = [n.strip() for n in line.split("+") if n.strip()]
        return [] if names in ([], ["base"]) else names
    return []


def find_marker(folder: Path) -> Path | None:
    for d in [folder, *folder.parents]:
        if (d / MARKER).is_file():
            return d / MARKER
        if (d / ".git").exists():
            return None
    return None


def lookup(name: str, near: Path | None = None, model_key: str | None = None) -> Path:
    if name.endswith(".ecpl"):
        p = Path(name).expanduser()
        p = p if p.is_absolute() or near is None else near / p
        if p.is_file():
            return p
        raise FileNotFoundError(f"cartridge {name} not found")
    dirs = ([near] if near else []) + library_dirs(model_key)
    for d in dirs:
        if (d / f"{name}.ecpl").is_file():
            return d / f"{name}.ecpl"
    raise FileNotFoundError(f"cartridge {name} not found (looked in {', '.join(str(d) for d in dirs)})")


def names_to_paths(text: str, near: Path | None = None, model_key: str | None = None) -> list[Path]:
    return [lookup(n, near, model_key) for n in parse_line(text)]


def git_repo(folder: Path) -> str | None:
    """owner/name of the origin remote of the git repository the folder is in."""
    for d in [folder, *folder.parents]:
        cfg = d / ".git" / "config"
        if cfg.is_file():
            c = configparser.ConfigParser(strict=False)
            try:
                c.read(cfg, encoding="utf-8")
                url = c.get('remote "origin"', "url", fallback="")
            except configparser.Error:
                return None
            m = re.search(r"[:/]([^/:]+)/([^/]+?)(?:\.git)?/?$", url.strip())
            return f"{m.group(1)}/{m.group(2)}".lower() if m else None
    return None


def header(path: Path) -> tuple[bytes, dict]:
    """(base model fingerprint, metadata) of an .ecpl, after checking the whole file (python/ecqformat.py)."""
    import ecqformat

    try:
        e = ecqformat.read_ecpl(Path(path).read_bytes())
    except (struct.error, zlib.error, UnicodeDecodeError, json.JSONDecodeError) as err:
        raise ValueError(f"{Path(path).name}: damaged ECPL file ({err})") from None
    return e["fingerprint"], e["meta"]


def by_repo(repo: str, model_key: str | None = None, fingerprint: bytes | None = None) -> list[Path]:
    found, seen = [], set()
    for d in library_dirs(model_key):
        for f in sorted(d.glob("*.ecpl")) if d.is_dir() else []:
            try:
                fp, meta = header(f)
            except (OSError, ValueError):
                continue
            if fingerprint is not None and fp != fingerprint:
                continue
            if str(meta.get("repo", "")).lower() == repo and f.resolve() not in seen:
                seen.add(f.resolve())
                found.append(f)
    return found


def resolve(folder, model_key: str | None = None, fingerprint: bytes | None = None) -> tuple[list[Path], str]:
    """(cartridges in order, why) for a folder."""
    folder = Path(folder).expanduser().resolve()
    marker = find_marker(folder)
    if marker:
        names = parse_line(marker.read_text(encoding="utf-8"))
        return [lookup(n, marker.parent, model_key) for n in names], f"{MARKER} in {marker.parent}"
    repo = git_repo(folder)
    if repo:
        found = by_repo(repo, model_key, fingerprint)
        if found:
            return found, f"git remote {repo}"
    return [], "no .ectoquant file and no cartridge for this repository"


def label(paths) -> str:
    return " + ".join(Path(p).stem for p in paths) or "base"
