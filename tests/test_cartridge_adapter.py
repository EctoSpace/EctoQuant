"""ectoquant/cartridges.py with an engine that has only set_cartridges, reset and generate (the shape of the Windows
CUDA engine): names and .ectoquant folders resolve, a changed set drops the cache, an unchanged one keeps it, and a
request's set is applied before generating. ectoquant serve on a free local port with the same fake engine: with no
--ecpl or --folder the server keeps the set the engine opened with, and an unknown cartridge is a 400 that names only
cartridges, never a folder. Runs anywhere: no model, no GPU.

uv run python -B -m unittest tests/test_cartridge_adapter.py
"""

from __future__ import annotations

import json
import os
import queue
import sys
import tempfile
import threading
import types
import unittest
import urllib.error
import urllib.request
from pathlib import Path
from unittest import mock

from ectoquant import cartridges as CT


class FakeCuda:
    def __init__(self, model_path):
        self.model_path = Path(model_path)
        self.cartridges: list[str] = []
        self.resets = 0
        self.generated_with = None

    def set_cartridges(self, paths):
        self.cartridges = [str(p) for p in paths]

    def reset(self):
        self.resets += 1

    def generate(self, messages, **kw):
        self.generated_with = list(self.cartridges)
        yield ("done", {"messages": messages, **kw})


class AdapterTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.lib = Path(self.tmp.name) / "lib"
        self.lib.mkdir()
        for n in ("a", "b"):
            (self.lib / f"{n}.ecpl").write_bytes(b"not parsed by the adapter")
        self.env = os.environ.get("ECTOQUANT_CARTRIDGES")
        os.environ["ECTOQUANT_CARTRIDGES"] = str(self.lib)
        self.eng = FakeCuda(Path(self.tmp.name) / "tiny-model.ecqf")

    def tearDown(self):
        if self.env is None:
            os.environ.pop("ECTOQUANT_CARTRIDGES", None)
        else:
            os.environ["ECTOQUANT_CARTRIDGES"] = self.env
        self.tmp.cleanup()

    def test_names_and_base(self):
        self.assertEqual(CT.find(self.eng, "a + b"), [self.lib / "a.ecpl", self.lib / "b.ecpl"])
        self.assertEqual(CT.find(self.eng, ["b", "base"]), [self.lib / "b.ecpl"])
        self.assertEqual(CT.find(self.eng, "base"), [])
        self.assertEqual(CT.find(self.eng, None), [])
        with self.assertRaises(ValueError):
            CT.find(self.eng, "missing")

    def test_model_folder_first(self):
        (Path(self.tmp.name) / "a.ecpl").write_bytes(b"next to the model")
        self.assertEqual(CT.find(self.eng, "a"), [Path(self.tmp.name).resolve() / "a.ecpl"])
        self.assertEqual(CT.find(self.eng, "b"), [self.lib / "b.ecpl"])
        self.assertEqual(CT.find(self.eng, [str(self.lib / "b.ecpl")]), [self.lib / "b.ecpl"])

    def test_unknown_names_only_cartridges(self):
        for spec, shown in (("a + missing", "missing"), ([str(Path(self.tmp.name) / "gone.ecpl")], "gone.ecpl")):
            with self.assertRaises(CT.UnknownCartridge) as cm:
                CT.find(self.eng, spec)
            msg = str(cm.exception)
            self.assertTrue(msg.startswith(f"unknown cartridge {shown}; available: base"), msg)
            self.assertNotIn(self.tmp.name, msg)
            self.assertEqual(CT.public_message(cm.exception), msg)

    def test_public_message_drops_folders(self):
        lib = str(self.lib)
        msg = CT.public_message(ValueError(f"cartridge {lib}{os.sep}a.ecpl refused (looked in {lib}, {Path.home()})"))
        self.assertIn("a.ecpl refused", msg)
        self.assertNotIn(lib, msg)
        self.assertNotIn(str(Path.home()), msg)
        self.assertEqual(CT.public_message(ValueError("see http://127.0.0.1:11434/v1, 3/4 bit")), "see http://127.0.0.1:11434/v1, 3/4 bit")
        for p in ("/Volumes/External SSD/My Cartridges/secret_skill.ecpl",
                  r"C:\Program Files\Jane Doe\My Models\secret_skill.ecpl",
                  f"{Path.home()}/My Secret Folder/Sub Dir/secret_skill.ecpl"):
            cleaned = CT.public_message(ValueError(f"cartridge {p} refused"))
            self.assertEqual(cleaned, "cartridge secret_skill.ecpl refused")
            for leak in ("External SSD", "My Cartridges", "Jane Doe", "My Models", "My Secret Folder", "Sub Dir"):
                self.assertNotIn(leak, cleaned)

    def test_folder_marker(self):
        proj = Path(self.tmp.name) / "proj"
        proj.mkdir()
        (proj / ".ectoquant").write_text("b + a  # style first\n", encoding="utf-8")
        self.assertEqual(CT.find(self.eng, None, proj), [self.lib / "b.ecpl", self.lib / "a.ecpl"])

    def test_apply_resets_only_on_change(self):
        paths = CT.find(self.eng, "a + b")
        self.assertTrue(CT.apply(self.eng, paths))
        self.assertEqual((CT.label(self.eng), self.eng.resets), ("a + b", 1))
        self.assertFalse(CT.apply(self.eng, paths))
        self.assertEqual(self.eng.resets, 1)
        self.assertTrue(CT.apply(self.eng, []))
        self.assertEqual((CT.label(self.eng), self.eng.resets), ("base", 2))

    def test_generate_applies_request_set(self):
        evs = list(CT.generate(self.eng, cartridges=CT.find(self.eng, "b"), messages=[{"role": "user", "content": "hi"}],
                               max_tokens=4))
        self.assertEqual(self.eng.generated_with, [str(self.lib / "b.ecpl")])
        self.assertEqual(evs[-1][1]["max_tokens"], 4)
        list(CT.generate(self.eng, messages=[]))  # None keeps the set in use
        self.assertEqual(self.eng.generated_with, [str(self.lib / "b.ecpl")])

    def test_library_lists_folder(self):
        import ecqformat as ef  # python/ is on the path once ectoquant.cartridges is imported

        plate = ef.Plate("layers.0.x", [1], 2, 0.01, bytes([1, 2]))
        (self.lib / "c.ecpl").write_bytes(ef.build_ecpl([plate], bytes(32), {"name": "c", "repo": "o/r"}))
        got = [(n, m.get("repo")) for n, _, m in CT.library(self.eng)]
        self.assertEqual(got, [("c", "o/r")])  # a and b are placeholders with no readable header: skipped


def _ecpl(path: Path, name: str):
    import ecqformat as ef

    path.write_bytes(ef.build_ecpl([ef.Plate("layers.0.x", [1], 2, 0.01, bytes([1, 2]))], bytes(32), {"name": name}))


class ServerTest(unittest.TestCase):
    """The real server (ectoquant/server.py) on a free local port, with FakeCuda as the engine; the engine opens with
    cartridge a already applied, as one given to its constructor is."""

    @classmethod
    def setUpClass(cls):
        from ectoquant import server as S

        cls.S = S
        cls.tmp = tempfile.TemporaryDirectory()
        cls.lib = Path(cls.tmp.name) / "lib"
        cls.lib.mkdir()
        for n in ("a", "b"):
            _ecpl(cls.lib / f"{n}.ecpl", n)
        cls.env = mock.patch.dict(os.environ, {"ECTOQUANT_CARTRIDGES": str(cls.lib)})
        cls.env.start()
        cls.eng = FakeCuda(Path(cls.tmp.name) / "tiny-model.ecqf")
        cls.eng.set_cartridges([cls.lib / "a.ecpl"])
        S.STATE.update(model_id="tiny-model", engine=None, error=None, jobs=queue.Queue(), ready=threading.Event(),
                       cartridges=[], host="127.0.0.1", cors_origins=(), allow_request_folders=False)
        fake_backend = types.SimpleNamespace(open_engine=lambda *a, **k: cls.eng)
        with mock.patch.dict(sys.modules, {"ectoquant.backend": fake_backend}):
            threading.Thread(target=S.worker, args=(cls.eng.model_path, "off"), daemon=True).start()
            if not S.STATE["ready"].wait(30):
                raise RuntimeError("the worker did not start")
        cls.httpd = S.Server(("127.0.0.1", 0), S.Handler)
        threading.Thread(target=cls.httpd.serve_forever, daemon=True).start()
        cls.base = f"http://127.0.0.1:{cls.httpd.server_address[1]}"

    @classmethod
    def tearDownClass(cls):
        cls.httpd.shutdown()
        cls.httpd.server_close()
        cls.S.STATE.update(engine=None, cartridges=[])
        cls.env.stop()
        cls.tmp.cleanup()

    def call(self, path, body=None, headers=None):
        hdrs = {"Content-Type": "application/json", **(headers or {})}
        req = urllib.request.Request(self.base + path, data=None if body is None else json.dumps(body).encode(),
                                     headers=hdrs)
        try:
            with urllib.request.urlopen(req, timeout=30) as r:
                return r.status, r.read().decode(), dict(r.headers)
        except urllib.error.HTTPError as e:
            return e.code, e.read().decode(), dict(e.headers)

    def chat(self, **extra):
        return self.call("/v1/chat/completions", {"model": "tiny-model", "messages": [{"role": "user", "content": "hi"}],
                                                  "max_tokens": 4, **extra})

    def test_keeps_engine_set_as_default(self):
        self.assertEqual(self.S.STATE["cartridges"], [self.lib / "a.ecpl"])
        code, body, hdrs = self.call("/v1/cartridges")
        self.assertEqual(code, 200)
        self.assertNotIn("Access-Control-Allow-Origin", hdrs)
        info = json.loads(body)
        self.assertEqual((info["server_default"], [d["id"] for d in info["data"]][:2]), ("a", ["a", "b"]))
        self.assertEqual(self.chat()[0], 200)
        self.assertEqual(self.eng.generated_with, [str(self.lib / "a.ecpl")])
        self.assertEqual(self.chat(cartridges="b")[0], 200)
        self.assertEqual(self.eng.generated_with, [str(self.lib / "b.ecpl")])
        self.assertEqual(self.chat()[0], 200)
        self.assertEqual(self.eng.generated_with, [str(self.lib / "a.ecpl")])

    def test_unknown_is_400_without_folders(self):
        answers = [self.chat(cartridges="missing"),
                   self.call("/api/chat", {"model": "tiny-model", "messages": [{"role": "user", "content": "hi"}],
                                           "stream": False, "cartridges": "missing"})]
        for (code, text, _), shown, ollama in zip(answers, ("missing", "missing"), (False, True)):
            self.assertEqual(code, 400, text)
            body = json.loads(text)
            msg = body["error"] if ollama else body["error"]["message"]
            self.assertTrue(msg.startswith(f"unknown cartridge {shown}; available: base, a, b"), msg)
            for secret in (self.tmp.name, str(Path.home()), "secret"):
                self.assertNotIn(secret, text)
        self.assertEqual(self.chat()[0], 200)

    def test_http_security_lockdown(self):
        # 1. File paths, traversal, and folder field are refused with 400 over HTTP.
        for bad in ({"cartridges": ["C:/secret/dir/gone.ecpl"]}, {"cartridges": "../a"}, {"cartridges": "a.ecpl"},
                    {"folder": str(self.tmp.name)}, {"max_tokens": "abc"}, {"max_tokens": 0}):
            code, text, _ = self.chat(**bad)
            self.assertEqual(code, 400, f"expected 400 for {bad}, got {code}: {text}")
            self.assertNotIn(self.tmp.name, text)
            self.assertNotIn("secret", text)
        # 2. Cross-origin browser request refused with 403 and no CORS header by default.
        code, _, hdrs = self.call("/v1/models", headers={"Origin": "https://evil.example"})
        self.assertEqual(code, 403)
        self.assertNotIn("Access-Control-Allow-Origin", hdrs)
        # 3. DNS-rebinding Host header refused with 403.
        code, _, _ = self.call("/v1/models", headers={"Host": "evil.example"})
        self.assertEqual(code, 403)
        # 4. Non-loopback host refused without --allow-lan.
        self.assertEqual(self.S.run(self.eng.model_path, host="0.0.0.0", port=0), 1)


class StartFailureTest(unittest.TestCase):
    """serve --ecpl with an unknown name: the start fails with the short message, and the worker closes the engine it
    opened (a CUDA engine left to interpreter shutdown crashed the process instead of exiting with 1)."""

    def test_closes_engine_and_reports_name(self):
        from ectoquant import server as S

        class Closing(FakeCuda):
            closed = 0

            def close(self):
                self.closed += 1

        saved = dict(S.STATE)
        with tempfile.TemporaryDirectory() as tmp:
            eng = Closing(Path(tmp) / "tiny-model.ecqf")
            S.STATE.update(engine=None, error=None, ready=threading.Event(), cartridges=[])
            fake_backend = types.SimpleNamespace(open_engine=lambda *a, **k: eng)
            try:
                with mock.patch.dict(os.environ, {"ECTOQUANT_CARTRIDGES": tmp}), \
                        mock.patch.dict(sys.modules, {"ectoquant.backend": fake_backend}), \
                        mock.patch.object(S, "log", lambda *a, **k: None):
                    S.worker(eng.model_path, "off", ["missing"])
                self.assertTrue(S.STATE["ready"].is_set())
                self.assertIsNone(S.STATE["engine"])
                self.assertEqual(S.STATE["error"], "UnknownCartridge: unknown cartridge missing; available: base")
                self.assertEqual(eng.closed, 1)
            finally:
                S.STATE.clear()
                S.STATE.update(saved)


if __name__ == "__main__":
    unittest.main()
