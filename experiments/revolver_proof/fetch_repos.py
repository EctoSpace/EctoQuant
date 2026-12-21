#!/usr/bin/env python3
"""Fetch the two public repositories of the proof at their pinned commits into work/repos/ (not committed).

uv run python -B experiments/revolver_proof/fetch_repos.py
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
WORK = HERE / "work" / "repos"


def git(*args, cwd=None):
    subprocess.run(["git", *args], cwd=cwd, check=True, stdout=subprocess.DEVNULL)


def fetch(name: str, spec: dict) -> Path:
    dest = WORK / name
    if not (dest / ".git").exists():
        dest.mkdir(parents=True, exist_ok=True)
        git("init", "-q", cwd=dest)
        git("remote", "add", "origin", spec["url"] + ".git", cwd=dest)
    git("fetch", "-q", "--depth", "1", "origin", spec["commit"], cwd=dest)
    git("checkout", "-q", "--detach", spec["commit"], cwd=dest)
    head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=dest, check=True, capture_output=True, text=True).stdout.strip()
    if head != spec["commit"]:
        sys.exit(f"{name}: checked out {head}, expected {spec['commit']}")
    lic = (dest / "LICENSE").read_text(encoding="utf-8", errors="replace")
    want = {"MIT": "MIT License", "Apache-2.0": "Apache License"}[spec["license"]]
    if want not in lic:
        sys.exit(f"{name}: LICENSE does not read as {spec['license']}")
    return dest


def main() -> int:
    specs = json.loads((HERE / "repos.json").read_text())
    for name, spec in specs.items():
        d = fetch(name, spec)
        print(f"{name}: {spec['repo']} at {spec['commit'][:12]} ({spec['license']}) in {d.relative_to(HERE.parents[1])}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
