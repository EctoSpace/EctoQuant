"""Tests for ectoquant/models.py: finding models, choosing among several, and the menu when there is none. Every
model here is a small stand-in file in a temporary folder; nothing is downloaded and no model is loaded.

uv run python -m unittest tests.test_models
"""

from __future__ import annotations

import io
import json
import os
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest import mock

from ectoquant import models as M


def make_model(folder: Path, stem="qwen4-35b-a3b", kind="qwen4_moe", side=True, size=1024) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    f = folder / f"{stem}.ecqf"
    f.write_bytes(b"\0" * size)
    if side:
        s = folder / f"{stem}.sidecars"
        s.mkdir(exist_ok=True)
        for n in M.NEEDED_SIDE:
            (s / n).write_text("{}")
        (s / "config.json").write_text(json.dumps({"model_type": kind}))
        (s / "mtp.ecqf").write_bytes(b"\0")
    return f


class Answers:
    """Typed answers in order; past the end it acts like a closed stdin."""

    def __init__(self, *answers, hook=None):
        self.answers = list(answers)
        self.prompts = []
        self.hook = hook

    def __call__(self, prompt):
        self.prompts.append(prompt)
        if self.hook:
            self.hook(len(self.prompts))
        if not self.answers:
            raise EOFError
        return self.answers.pop(0)


class ModelsTest(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp()).resolve()
        self.project = self.tmp / "project_models"
        self.project.mkdir()
        self.env = mock.patch.dict(os.environ, {
            "ECTOQUANT_CONFIG": str(self.tmp / "cfg" / "config.json"),
            "HF_HUB_CACHE": str(self.tmp / "hub"),
            "HF_HUB_OFFLINE": "1",
            "HF_TOKEN": "hf_test_token_not_real",
            "ECTOQUANT_MODELS": "",
        })
        self.env.start()
        self.proj = mock.patch.object(M, "PROJECT_MODELS", self.project)
        self.proj.start()
        self.no_net = mock.patch("huggingface_hub.snapshot_download", side_effect=AssertionError("a test reached the real download"))
        self.no_net.start()
        self.out = []

    def tearDown(self):
        self.no_net.stop()
        self.proj.stop()
        self.env.stop()

    def say(self, *a):
        self.out.append(" ".join(str(x) for x in a))

    def text(self):
        return "\n".join(self.out)

    # ------------------------------------------------------------------ what counts as a model
    def test_problem_reasons(self):
        ok = make_model(self.tmp / "a")
        self.assertIsNone(M.problem(ok))
        bare = make_model(self.tmp / "b", side=False)
        self.assertIn("no qwen4-35b-a3b.sidecars folder", M.problem(bare))
        other = make_model(self.tmp / "c", stem="qwen3.8-27b-v2", kind="qwen3_next")
        self.assertIn("model type qwen3_next", M.problem(other))
        (self.tmp / "a" / "qwen4-35b-a3b.sidecars" / "tokenizer.json").unlink()
        self.assertIn("lacks tokenizer.json", M.problem(ok))
        self.assertEqual(M.problem(self.tmp / "missing.ecqf"), "file not found")

    def test_model_id_keeps_the_served_name(self):
        self.assertEqual(M.model_id(Path("x/qwen4-35b-a3b.ecqf")), "qwen4-35b-a3b-ectoquant")
        self.assertEqual(M.model_id(Path("x/my-ectoquant.ecqf")), "my-ectoquant")

    def test_scan_leaves_out_sidecar_heads_and_counts_each_file_once(self):
        f = make_model(self.project)
        make_model(self.project, stem="qwen3.8-27b-v2", side=False)
        ok, skipped = M.scan([self.project, self.project])
        self.assertEqual(ok, [f])
        self.assertEqual([s.name for s, _ in skipped], ["qwen3.8-27b-v2.ecqf"])

    def test_one_folder_down_and_hf_cache_are_searched(self):
        nested = make_model(self.tmp / "dl" / "Qwen4-35B-A3B-EctoQuant")
        ok, _ = M.scan([self.tmp / "dl"])
        self.assertEqual(ok, [nested])
        snap = self.tmp / "hub" / "models--EctoSpace--Qwen4-35B-A3B-EctoQuant" / "snapshots" / "abc"
        cached = make_model(snap)
        f, code = M.resolve(ask=Answers(), tty=True, out=self.say)
        self.assertEqual((f, code), (cached, 0))

    # ------------------------------------------------------------------ one or several
    def test_one_model_is_used_without_a_question(self):
        f = make_model(self.project)
        ask = Answers()
        self.assertEqual(M.resolve(ask=ask, tty=True, out=self.say), (f, 0))
        self.assertEqual(ask.prompts, [])
        self.assertEqual(self.out, [])

    def test_several_models_offer_a_choice(self):
        a = make_model(self.project)
        b = make_model(self.tmp / "other", stem="qwen4-35b-a3b-v2")
        with mock.patch.dict(os.environ, {"ECTOQUANT_MODELS": str(self.tmp / "other")}):
            ask = Answers("")
            f, code = M.resolve(ask=ask, tty=True, out=self.say)
            self.assertEqual((f, code), (a, 0), "Enter takes this project's model when none was used before")
            self.assertIn("2 models found:", self.text())
            self.assertEqual(ask.prompts, ["Which one? 1 to 2 [1]: "])
            self.out.clear()
            f, _ = M.resolve(ask=Answers("9", "x", "2"), tty=True, out=self.say)
            self.assertEqual(f, b)
            self.assertIn("Type a number from 1 to 2", self.text())
            self.out.clear()
            f, _ = M.resolve(ask=Answers(""), tty=True, out=self.say)
            self.assertEqual(f, b, "the model used last time comes first")
            self.assertIn("(last used)", self.text())

    def test_several_models_without_a_terminal_take_the_first(self):
        a = make_model(self.project)
        make_model(self.tmp / "other", stem="qwen4-35b-a3b-v2")
        with mock.patch.dict(os.environ, {"ECTOQUANT_MODELS": str(self.tmp / "other")}):
            ask = Answers()
            f, code = M.resolve(ask=ask, tty=False, out=self.say)
        self.assertEqual((f, code), (a, 0))
        self.assertEqual(ask.prompts, [])
        self.assertIn("Pick another with --model FILE", self.text())

    def test_model_flag_file_or_folder(self):
        a = make_model(self.tmp / "x")
        self.assertEqual(M.resolve(str(a), tty=True, out=self.say), (a, 0))
        self.assertEqual(M.resolve(str(self.tmp / "x"), tty=True, out=self.say), (a, 0))
        f, code = M.resolve(str(self.tmp / "nope.ecqf"), tty=True, out=self.say)
        self.assertEqual((f, code), (None, 1))
        self.assertIn("file not found", self.text())

    def test_models_dir_flag_is_remembered(self):
        d = self.tmp / "ext"
        a = make_model(d)
        self.assertEqual(M.resolve(models_dirs=[str(d)], ask=Answers(), tty=True, out=self.say), (a, 0))
        self.assertIn("Remembered", self.text())
        self.assertEqual(M.resolve(ask=Answers(), tty=True, out=self.say), (a, 0))
        self.assertTrue(M.forget_dir(d))
        self.assertFalse(M.forget_dir(d))

    # ------------------------------------------------------------------ none found
    def test_none_found_without_a_terminal_explains_and_fails(self):
        ask = Answers()
        f, code = M.resolve(ask=ask, tty=False, out=self.say)
        self.assertEqual((f, code), (None, 1))
        self.assertEqual(ask.prompts, [])
        t = self.text()
        self.assertIn(M.REPO_URL, t)
        self.assertIn(str(self.project), t)
        self.assertIn("--models-dir FOLDER", t)

    def test_skip_and_closed_input(self):
        self.assertEqual(M.resolve(ask=Answers("4"), tty=True, out=self.say), (None, 0))
        self.assertIn("Skipped.", self.text())
        self.assertEqual(M.resolve(ask=Answers(), tty=True, out=self.say), (None, 0))

    def test_folder_choice_typed_with_quotes_and_remembered(self):
        d = self.tmp / "my models"
        a = make_model(d)
        f, code = M.resolve(ask=Answers("3", f"'{d}'"), tty=True, out=self.say)
        self.assertEqual((f, code), (a, 0))
        self.assertIn("Remembered", self.text())
        self.assertEqual(M.resolve(ask=Answers(), tty=True, out=self.say), (a, 0))

    def test_folder_choice_dragged_with_escaped_spaces_or_the_file(self):
        if os.name == "nt":
            self.skipTest("backslash is the path separator on Windows")
        self.assertEqual(M.clean_typed_path("/a/my\\ models "), Path("/a/my models"))
        self.assertEqual(M.clean_typed_path('"/a/b/qwen4-35b-a3b.ecqf"'), Path("/a/b"))

    def test_folder_choice_without_a_model_says_why_and_asks_again(self):
        bad = self.tmp / "bad"
        make_model(bad, side=False)
        f, code = M.resolve(ask=Answers("3", str(bad), "4"), tty=True, out=self.say)
        self.assertEqual((f, code), (None, 0))
        self.assertIn("no qwen4-35b-a3b.sidecars folder", self.text())

    def test_manual_choice_waits_for_the_files(self):
        def drop_files(n):
            if n == 4:  # the files arrive while the third Enter is awaited
                make_model(self.project)

        ask = Answers("2", "", "", "", hook=drop_files)
        f, code = M.resolve(ask=ask, tty=True, out=self.say)
        self.assertEqual(ask.prompts[1:], ["Press Enter when the files are there (or type s to go back): "] * 3)
        self.assertEqual((f, code), (self.project / "qwen4-35b-a3b.ecqf", 0))
        t = self.text()
        self.assertIn(f"{M.REPO_URL}/tree/main", t)
        self.assertIn(f"Put both into this folder: {self.project}", t)
        self.assertIn("Still no model", t)

    def test_manual_choice_can_go_back(self):
        f, code = M.resolve(ask=Answers("2", "s", "4"), tty=True, out=self.say)
        self.assertEqual((f, code), (None, 0))

    def test_download_choice_is_the_default(self):
        calls = []

        def fetch(**kw):
            calls.append(kw)
            make_model(Path(kw["local_dir"]))

        with mock.patch.object(M, "free_gib", return_value=500.0):
            f, code = M.resolve(ask=Answers(""), tty=True, out=self.say, fetch=fetch)
        self.assertEqual((f, code), (self.project / "qwen4-35b-a3b.ecqf", 0))
        self.assertEqual(calls[0]["repo_id"], M.REPO)
        self.assertEqual(calls[0]["allow_patterns"], ["qwen4-35b-a3b.ecqf", "qwen4-35b-a3b.sidecars/*"])

    def test_download_needs_disk_and_reports_failures(self):
        with mock.patch.object(M, "free_gib", return_value=10.0):
            f, _ = M.resolve(ask=Answers("1", "4"), tty=True, out=self.say, fetch=lambda **kw: None)
        self.assertIsNone(f)
        self.assertIn("Not enough free disk", self.text())
        self.out.clear()

        def broken(**kw):
            raise OSError("network is down")

        with mock.patch.object(M, "free_gib", return_value=500.0):
            f, _ = M.resolve(ask=Answers("1", "4"), tty=True, out=self.say, fetch=broken)
        self.assertIsNone(f)
        self.assertIn("Download failed: network is down", self.text())

    def test_download_without_login_offers_it(self):
        with mock.patch.dict(os.environ, {"HF_TOKEN": ""}), mock.patch.object(M, "free_gib", return_value=500.0), \
                mock.patch("huggingface_hub.get_token", return_value=None), \
                mock.patch.object(M, "hf_login", return_value=True) as login:
            M.resolve(ask=Answers("1", "", "4"), tty=True, out=self.say, fetch=lambda **kw: None)
        self.assertEqual(login.call_count, 1)
        self.assertIn("not logged in to Hugging Face", self.text())

    def test_no_offer_on_a_computer_that_cannot_run_it(self):
        ask = Answers()
        f, code = M.resolve(ask=ask, tty=True, out=self.say, gate=lambda: "it needs an Apple silicon Mac.")
        self.assertEqual((f, code), (None, 1))
        self.assertEqual(ask.prompts, [])
        self.assertIn("No model found, and it needs an Apple silicon Mac.", self.text())
        found = make_model(self.project)
        self.assertEqual(M.resolve(ask=Answers(), tty=True, out=self.say, gate=lambda: "no"), (found, 0),
                         "a model already in place is still used; only the offer to get one is held back")

    def test_cli_serve_on_windows_offers_no_download(self):
        from ectoquant import cli, doctor

        buf = io.StringIO()
        with redirect_stdout(buf), mock.patch.object(doctor, "qwen4_ok", return_value=("NO", "needs an Apple silicon Mac")), \
                mock.patch.object(M.Asker, "__init__", lambda self, ask=input, tty=None: (setattr(self, "ask", Answers()), setattr(self, "tty", True))[0]):
            code = cli.main(["serve"])
        self.assertEqual(code, 1)
        self.assertIn("cannot run here (NO): needs an Apple silicon Mac", buf.getvalue())
        self.assertNotIn("Choose 1 to 4", buf.getvalue())

    def test_asks_only_with_a_terminal_on_both_sides(self):
        with mock.patch("sys.stdin") as i, mock.patch("sys.stdout") as o:
            i.isatty.return_value, o.isatty.return_value = True, False
            self.assertFalse(M.Asker().tty, "output going to a log file")
            i.isatty.return_value, o.isatty.return_value = False, True
            self.assertFalse(M.Asker().tty, "input from a pipe")
            i.isatty.return_value, o.isatty.return_value = True, True
            self.assertTrue(M.Asker().tty)

    # ------------------------------------------------------------------ listing and the first line
    def test_listing_and_describe(self):
        f = make_model(self.project)
        make_model(self.project, stem="qwen3.8-27b-v2", side=False)
        t = M.listing()
        self.assertIn("qwen4-35b-a3b-ectoquant", t)
        self.assertIn("qwen3.8-27b-v2.ecqf: no qwen3.8-27b-v2.sidecars folder", t)
        self.assertIn("(this project)", t)
        self.assertTrue(M.describe(f).startswith("Model: qwen4-35b-a3b-ectoquant ("))

    def test_cli_prints_the_model_first(self):
        from ectoquant import cli

        f = make_model(self.project)
        buf = io.StringIO()
        with redirect_stdout(buf), mock.patch("ectoquant.start.verify", return_value=True), \
                mock.patch("ectoquant.server.run", return_value=0) as run:
            code = cli.main(["serve"])
        self.assertEqual(code, 0)
        self.assertTrue(buf.getvalue().startswith("Model: qwen4-35b-a3b-ectoquant"))
        self.assertEqual(run.call_args[0][0], f)


if __name__ == "__main__":
    unittest.main()
