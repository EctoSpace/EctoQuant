"""experiments/qwen4/ecq4_format.py verify_sidecars, which mlx_qwen4.tokenizer() runs before the Qwen4 runner reads its
tokenizer, chat template or generation config: matching pins pass, an altered or missing required file is refused,
an unpinned required file is refused, and an absent optional pinned file is skipped. Builds a tiny EctoQuant v3 file
with the real Writer and Reader. Needs numpy (a default dependency on Apple silicon, where the Qwen4 runner runs); it
skips where numpy is missing. No model, no MLX.

uv run python -B -m unittest tests/test_qwen4_sidecars.py
uv run --with numpy python -B -m unittest tests/test_qwen4_sidecars.py   (Windows, Linux, Intel Mac)
"""

from __future__ import annotations

import hashlib
import sys
import tempfile
import unittest
from pathlib import Path

try:
    import numpy as np
except ImportError:
    np = None
else:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments" / "qwen4"))
    import ecq4_format as E

FILES = {"tokenizer.json": b'{"model": "tiny"}', "chat_template.jinja": b"{{ messages }}",
         "generation_config.json": b'{"temperature": 0.6}'}


@unittest.skipIf(np is None, "numpy is not installed (run with: uv run --with numpy ...)")
class Qwen4SidecarPins(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        root = Path(self.tmp.name)
        self.side = root / "tiny.sidecars"
        self.side.mkdir()
        for n, b in FILES.items():
            (self.side / n).write_bytes(b)
        pins = {n: hashlib.sha256(b).hexdigest() for n, b in FILES.items()}
        pins["merges.txt"] = "0" * 64  # pinned but not shipped: skipped when absent
        w = E.Writer(root / "tiny.ecqf")
        w.add("w", np.arange(8, dtype=np.float32), "f32")
        w.close({"format": "test", "provenance": {"sidecar_sha256": pins}})
        self.manifest = E.Reader(root / "tiny.ecqf").manifest

    def tearDown(self):
        self.tmp.cleanup()

    def test_matching_files_pass(self):
        self.assertEqual(set(E.verify_sidecars(self.manifest, self.side)), set(FILES) | {"merges.txt"})

    def test_altered_file_refused(self):
        for n, body in FILES.items():
            with self.subTest(n):
                (self.side / n).write_bytes(body + b" ")
                with self.assertRaisesRegex(ValueError, "does not match the hash pinned"):
                    E.verify_sidecars(self.manifest, self.side)
                (self.side / n).write_bytes(body)

    def test_missing_required_refused(self):
        (self.side / "chat_template.jinja").unlink()
        with self.assertRaisesRegex(ValueError, "missing required sidecar"):
            E.verify_sidecars(self.manifest, self.side)

    def test_present_optional_pin_checked(self):
        (self.side / "merges.txt").write_bytes(b"x")
        with self.assertRaisesRegex(ValueError, "does not match"):
            E.verify_sidecars(self.manifest, self.side)

    def test_unpinned_required_refused(self):
        m = {"provenance": {"sidecar_sha256": {}}}
        with self.assertRaisesRegex(ValueError, "not pinned"):
            E.verify_sidecars(m, self.side)


if __name__ == "__main__":
    unittest.main()
