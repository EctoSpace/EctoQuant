"""Cartridge plates on a tiny random Qwen4 (the real layer code, small sizes, no model file): attaching changes
nothing, clearing returns the exact base, stacking applies R2(R1(x)), the trainer's gradient path reaches every plate,
and the server reads a request's cartridge choice.

uv run python -B -m unittest tests/test_qwen4_plates.py
"""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.dont_write_bytecode = True
sys.path.insert(0, str(ROOT / "experiments" / "qwen4"))
sys.path.insert(0, str(ROOT / "python"))

try:
    import numpy as np
    import mlx.core as mx
    import mlx_qwen4 as Q
    import qwen4_plates as P
except ImportError:  # no MLX or numpy (Linux, Windows): only ServerRequestTest runs
    mx = None

import ecqformat as ef  # noqa: E402

TINY = {"hidden_size": 256, "num_hidden_layers": 4, "layer_types": ["linear_attention"] * 3 + ["full_attention"],
        "num_experts": 8, "num_experts_per_tok": 2, "moe_intermediate_size": 128, "shared_expert_intermediate_size": 128,
        "num_attention_heads": 2, "num_key_value_heads": 1, "head_dim": 256, "partial_rotary_factor": 0.25,
        "rope_parameters": {"rope_theta": 10000000}, "linear_num_key_heads": 2, "linear_num_value_heads": 4,
        "linear_key_head_dim": 64, "linear_value_head_dim": 64, "linear_conv_kernel_dim": 4, "rms_norm_eps": 1e-6,
        "hc_count": 4, "hc_lowrank": 32, "ple_layer_ids": [], "vocab_size": 512}


class FakeReader:
    tensors = {"a": {"sha256": "00"}, "b": {"sha256": "11"}}


def tiny_model():
    mx.random.seed(0)
    model = Q.Model(Q.A(TINY))
    # random (not zero) norm and gate weights so every path carries signal
    from mlx.utils import tree_flatten, tree_unflatten

    params = [(k, mx.random.normal(v.shape) * 0.02) for k, v in tree_flatten(model.parameters())]
    model.update(tree_unflatten(params))
    mx.eval(model.parameters())
    return model


def cartridge(plates, path: Path, seed: int, sd: float = 0.3, inverse_of: Path | None = None, names=None,
              strides=(64, 1)) -> Path:
    out = []
    if inverse_of is not None:
        for p in ef.read_ecpl(inverse_of.read_bytes())["plates"]:
            q = np.frombuffer(p.q, dtype=np.int8).reshape(len(p.strides), p.half_dim)
            out.append(ef.Plate(p.name, p.strides[::-1], p.half_dim, p.scale, (-q[::-1]).astype(np.int8).tobytes()))
    else:
        rng = np.random.default_rng(seed)
        prm = {n: rng.normal(0, sd, (len(strides), plates.dim(n) // 2)) for n in names or plates.slots}
        path.write_bytes(P.build(prm, plates.fp, {"name": path.stem}, strides))
        return path
    path.write_bytes(ef.build_ecpl(out, plates.fp, {"name": path.stem}))
    return path


@unittest.skipIf(mx is None, "needs MLX")
class Qwen4PlatesTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = Path(tempfile.mkdtemp())
        cls.model = tiny_model()
        cls.ids = np.array([[5, 17, 300, 42, 9, 77, 120, 3, 64, 200, 11, 400]])  # over 8: the fused attention has a gradient
        cls.plain = cls.logits()
        cls.plates = P.Plates(cls.model, FakeReader())
        cls.untouched = len(cls.plates.mods) == 0 and cls.model.layers[0].mlp.switch_mlp.__class__.__name__ == "SwitchGLU"
        cls.a = cartridge(cls.plates, cls.tmp / "a.ecpl", 1)
        cls.b = cartridge(cls.plates, cls.tmp / "b.ecpl", 2)
        cls.a_inv = cartridge(cls.plates, cls.tmp / "a_inv.ecpl", 0, inverse_of=cls.a)

    @classmethod
    def logits(cls):
        y = cls.model(cls.ids).astype(mx.float32)
        mx.eval(y)
        return y

    def tearDown(self):
        self.plates.clear()

    def test_inputs_covered(self):
        self.assertTrue(self.untouched)  # nothing wrapped before a cartridge is used
        names = set(self.plates.slots)
        self.assertEqual(len(names), 3 * 7 + 8)
        self.assertIn("layers.0.linear_attn.out_proj", names)
        self.assertIn("layers.3.self_attn.o_proj", names)
        self.assertIn("layers.2.mlp.switch_mlp", names)
        self.assertEqual(self.plates.dim("layers.3.self_attn.o_proj"), 512)
        mlp = [t[0] for t in P.targets(self.model, 1, 2, "mlp")]
        mixer = [t[0] for t in P.targets(self.model, 1, 2, "mixer")]
        self.assertEqual(len(mlp), 8)
        self.assertEqual(len(mixer), 6)
        self.assertFalse(set(mlp) & set(mixer))

    def test_disjoint_slots_and_four_stages(self):
        mlp = [t[0] for t in P.targets(self.model, 0, 3, "mlp")]
        mixer = [t[0] for t in P.targets(self.model, 0, 3, "mixer")]
        c = cartridge(self.plates, self.tmp / "c.ecpl", 3, names=mlp, strides=(64, 16, 4, 1))
        d = cartridge(self.plates, self.tmp / "d.ecpl", 4, names=mixer)
        self.plates.set([c, d])
        cd = self.logits()
        self.plates.set([d, c])
        self.assertTrue(mx.array_equal(self.logits(), cd).item())  # disjoint inputs: order cannot matter
        self.plates.set([c])
        self.assertFalse(mx.array_equal(self.logits(), self.plain).item())
        self.plates.clear()
        self.assertTrue(mx.array_equal(self.logits(), self.plain).item())

    def test_attached_and_cleared_are_exact(self):
        self.assertTrue(mx.array_equal(self.logits(), self.plain).item())
        self.plates.set([self.a])
        self.assertFalse(mx.array_equal(self.logits(), self.plain).item())
        self.plates.clear()
        self.assertTrue(mx.array_equal(self.logits(), self.plain).item())

    def test_swaps_are_repeatable(self):
        self.plates.set([self.a, self.b])
        first = self.logits()
        self.plates.set([self.b])
        self.plates.set([self.a, self.b])
        self.assertTrue(mx.array_equal(self.logits(), first).item())
        self.assertEqual(self.plates.label(), "a + b")

    def test_stacking_order_and_inverse(self):
        self.plates.set([self.a, self.b])
        ab = self.logits()
        self.plates.set([self.b, self.a])
        ba = self.logits()
        self.assertGreater(float(mx.abs(ab - ba).max()), 1e-3)
        self.plates.set([self.a])
        eff = float(mx.abs(self.logits() - self.plain).max())
        self.plates.set([self.a, self.a_inv])
        self.assertLess(float(mx.abs(self.logits() - self.plain).max()), 0.02 * eff)

    def test_refuses_other_model_and_bad_files(self):
        other = self.tmp / "other.ecpl"
        other.write_bytes(ef.build_ecpl([], b"\1" * 32, {}))
        self.plates.set([self.a])
        with self.assertRaises(ValueError):
            self.plates.set([self.b, other])
        self.assertEqual(self.plates.label(), "a")  # unchanged after a refused set
        bad = self.tmp / "bad.ecpl"
        bad.write_bytes(ef.build_ecpl([ef.Plate("layers.0.mlp.switch_mlp", [64, 1], 64, 0.1, b"\0" * 128)],
                                      self.plates.fp, {}))
        with self.assertRaises(ValueError):
            self.plates.set([bad])
        with self.assertRaises(ValueError):
            self.plates.set([self.a] * 9)  # 18 stages on one input

    def test_gradient_reaches_every_plate(self):
        names = sorted(self.plates.slots)
        prm = {n: mx.zeros((2, self.plates.dim(n) // 2)) for n in names}

        def loss(p):
            for n in names:
                self.plates.wrap(n).set_train(p[n])
            return self.model(self.ids).astype(mx.float32)[0, -1, 7]

        import functools

        from mlx_lm.models import gated_delta as gd

        kernel = Q.gated_delta_update
        Q.gated_delta_update = functools.partial(gd.gated_delta_update, use_kernel=False)
        try:
            g = mx.grad(loss)(prm)
        finally:
            Q.gated_delta_update = kernel
            for n in names:
                self.plates.mods[n].set_train(None)
        zero = [n for n in names if float(mx.abs(g[n]).max()) == 0.0]
        self.assertEqual(zero, [])


class ServerRequestTest(unittest.TestCase):
    def test_cartridge_request(self):
        from ectoquant import server

        server.STATE["model_id"] = "qwen4-35b-a3b-ectoquant"
        cr = server.cartridge_request
        self.assertEqual(cr({}), {})
        self.assertEqual(cr({"model": "qwen4-35b-a3b-ectoquant:latest"}), {})
        self.assertEqual(cr({"model": "qwen4-35b-a3b-ectoquant:project_py+strict_style"}),
                         {"cartridge_spec": ["project_py", "strict_style"]})
        self.assertEqual(cr({"model": "qwen4-35b-a3b-ectoquant:base"}), {"cartridge_spec": "base"})
        self.assertEqual(cr({"model": "llama3:8b"}), {})
        self.assertEqual(cr({"cartridges": ["a", "b"], "model": "qwen4-35b-a3b-ectoquant:c"}), {"cartridge_spec": ["a", "b"]})
        # over HTTP a folder is refused unless the server was started with --allow-request-folders
        with self.assertRaises(ValueError):
            cr({"folder": "/x"}, allow_folders=False)
        self.assertEqual(cr({"folder": "/x"}, allow_folders=True), {"folder": "/x"})
        # only bare library names: no paths, no .ecpl files, no parent folders
        for bad in ("../x", "/tmp/a.ecpl", "a.ecpl", "a/b", 3):
            with self.assertRaises(ValueError):
                cr({"cartridges": bad})


if __name__ == "__main__":
    unittest.main()
