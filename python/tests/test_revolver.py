"""Tests for python/revolver.py folder resolution (no model is loaded).

uv run python -B -m unittest python/tests/test_revolver.py
"""

from __future__ import annotations

import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[2]
sys.dont_write_bytecode = True
sys.path.insert(0, str(ROOT / "python"))
import ecqformat as ef  # noqa: E402
import cartridge_select as C  # noqa: E402
import revolver as R  # noqa: E402


def cartridge(path: Path, repo: str | None = None) -> Path:
    meta = {"name": path.stem}
    if repo:
        meta["repo"] = repo
    path.write_bytes(ef.build_ecpl([], b"\0" * 32, meta))
    return path


class RevolverTest(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp()).resolve()
        self.lib = self.tmp / "lib"
        self.lib.mkdir()
        self.env = mock.patch.dict(os.environ, {"ECTOQUANT_CARTRIDGES": str(self.lib)})
        self.env.start()
        self.nolib = mock.patch.object(C, "LIBRARY", self.tmp / "no_library")
        self.nolib.start()

    def tearDown(self):
        self.nolib.stop()
        self.env.stop()

    def test_parse_line(self):
        self.assertEqual(R.parse_line("project_py + strict_style\n"), ["project_py", "strict_style"])
        self.assertEqual(R.parse_line("\n# comment\n  a  # why\nb\n"), ["a"])
        self.assertEqual(R.parse_line("base"), [])
        self.assertEqual(R.parse_line(""), [])

    def test_marker_names_resolve_next_to_it_then_in_the_library(self):
        proj = self.tmp / "proj"
        (proj / "src" / "deep").mkdir(parents=True)
        local = cartridge(proj / "mine.ecpl")
        shared = cartridge(self.lib / "strict_style.ecpl")
        (proj / ".ectoquant").write_text("mine + strict_style\n")
        paths, why = R.resolve(proj / "src" / "deep")
        self.assertEqual(paths, [local, shared])
        self.assertIn(".ectoquant", why)

    def test_marker_stops_at_the_git_root(self):
        outer = self.tmp / "outer"
        repo = outer / "repo"
        (repo / ".git").mkdir(parents=True)
        cartridge(self.lib / "x.ecpl")
        (outer / ".ectoquant").write_text("x\n")
        self.assertEqual(R.resolve(repo), ([], "no .ectoquant file and no cartridge for this repository"))

    def test_git_remote_picks_cartridges_made_for_that_repository(self):
        repo = self.tmp / "clone"
        (repo / ".git").mkdir(parents=True)
        (repo / ".git" / "config").write_text('[remote "origin"]\n\turl = https://github.com/Owner/Name.git\n')
        want = cartridge(self.lib / "proj.ecpl", repo="owner/name")
        cartridge(self.lib / "other.ecpl", repo="someone/else")
        paths, why = R.resolve(repo)
        self.assertEqual(paths, [want])
        self.assertEqual(why, "git remote owner/name")
        (repo / ".git" / "config").write_text('[remote "origin"]\n\turl = git@github.com:owner/name\n')
        self.assertEqual(R.resolve(repo)[0], [want])

    def test_base_and_missing(self):
        proj = self.tmp / "p"
        proj.mkdir()
        (proj / ".ectoquant").write_text("base\n")
        self.assertEqual(R.resolve(proj)[0], [])
        (proj / ".ectoquant").write_text("nope\n")
        with self.assertRaises(FileNotFoundError):
            R.resolve(proj)

    def test_repo_match_skips_cartridges_for_another_model(self):
        repo = self.tmp / "clone2"
        (repo / ".git").mkdir(parents=True)
        (repo / ".git" / "config").write_text('[remote "origin"]\n\turl = https://github.com/o/n\n')
        mine = self.lib / "mine.ecpl"
        mine.write_bytes(ef.build_ecpl([], b"\1" * 32, {"repo": "o/n"}))
        cartridge(self.lib / "other_model.ecpl", repo="o/n")
        self.assertEqual(C.resolve(repo, fingerprint=b"\1" * 32)[0], [mine])
        self.assertEqual(len(C.resolve(repo)[0]), 2)
        fp, meta = C.header(mine)
        self.assertEqual((fp, meta), (b"\1" * 32, {"repo": "o/n"}))

    def test_explicit_paths(self):
        proj = self.tmp / "q"
        proj.mkdir()
        f = cartridge(proj / "rel.ecpl")
        (proj / ".ectoquant").write_text("rel.ecpl\n")
        self.assertEqual(R.resolve(proj)[0], [f])
        self.assertEqual(R.label([f, self.lib / "b.ecpl"]), "rel + b")
        self.assertEqual(R.label([]), "base")


if __name__ == "__main__":
    unittest.main()
