"""Unit test of the plate node against a mock UNet: no ComfyUI and no GPU needed (stubs stand in for comfy and folder_paths).

Run from the repository root (pytest also collects it):
  uv run --with torch --with safetensors --with numpy python comfyui_ectoquant_plate/tests/test_plate_core.py
"""

from __future__ import annotations

import os
import sys
import tempfile
import types

import torch
import torch.nn as nn

PKG = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REPO_PLATE = os.path.join(os.path.dirname(PKG), "demos", "image", "plate.safetensors")
sys.path.insert(0, os.path.dirname(PKG))


def install_stubs(key_map: dict[str, str], plate_dir: str) -> None:
    """Minimal stand-ins for the ComfyUI modules nodes.py imports."""
    comfy = types.ModuleType("comfy")
    utils = types.ModuleType("comfy.utils")
    utils.unet_to_diffusers = lambda cfg: key_map
    pe = types.ModuleType("comfy.patcher_extension")
    pe.WrappersMP = types.SimpleNamespace(APPLY_MODEL="apply_model")
    comfy.utils, comfy.patcher_extension = utils, pe
    fp = types.ModuleType("folder_paths")
    fp.models_dir = plate_dir
    fp.folder_names_and_paths = {}
    fp.get_filename_list = lambda name: sorted(os.listdir(plate_dir))
    fp.get_full_path_or_raise = lambda name, f: os.path.join(plate_dir, f)
    sys.modules.update({"comfy": comfy, "comfy.utils": utils, "comfy.patcher_extension": pe, "folder_paths": fp})


install_stubs({}, tempfile.gettempdir())  # the package __init__ imports nodes.py, which imports comfy
from comfyui_ectoquant_plate.plate_core import Plate, butterfly, plate_strides  # noqa: E402


class Attn(nn.Module):
    def __init__(self, dim: int, ctx: int) -> None:
        super().__init__()
        self.to_q = nn.Linear(dim, dim, bias=False)
        self.to_k = nn.Linear(ctx, dim, bias=False)
        self.to_v = nn.Linear(ctx, dim, bias=False)
        self.to_out = nn.Sequential(nn.Linear(dim, dim), nn.Dropout(0.0))

    def forward(self, x, ctx):
        q, k, v = self.to_q(x), self.to_k(ctx), self.to_v(ctx)
        w = torch.softmax(q @ k.transpose(-1, -2) / q.shape[-1] ** 0.5, dim=-1)
        return self.to_out(w @ v)


class Block(nn.Module):
    def __init__(self, dim: int, ctx: int) -> None:
        super().__init__()
        self.attn1 = Attn(dim, dim)
        self.attn2 = Attn(dim, ctx)

    def forward(self, x, ctx):
        x = x + self.attn1(x, x)
        return x + self.attn2(x, ctx)


class MockUNet(nn.Module):
    """Two transformer blocks with ComfyUI-style names (input_blocks.N.1.transformer_blocks.0.attnK.to_*)."""

    def __init__(self) -> None:
        super().__init__()
        self.input_blocks = nn.ModuleList([nn.ModuleList([nn.Identity(), nn.Module()]) for _ in range(2)])
        self.input_blocks[0][1].transformer_blocks = nn.ModuleList([Block(64, 96)])
        self.input_blocks[1][1].transformer_blocks = nn.ModuleList([Block(160, 96)])

    def forward(self, x, ctx):
        x = self.input_blocks[0][1].transformer_blocks[0](x, ctx)
        x = nn.functional.pad(x, (0, 96))
        return self.input_blocks[1][1].transformer_blocks[0](x, ctx)


COMFY_PREFIX = {0: "input_blocks.0.1.transformer_blocks.0", 1: "input_blocks.1.1.transformer_blocks.0"}
DIFF_PREFIX = {0: "down_blocks.0.attentions.0.transformer_blocks.0", 1: "down_blocks.1.attentions.0.transformer_blocks.0"}
LEAVES = [f"{a}.{p}" for a in ("attn1", "attn2") for p in ("to_q", "to_k", "to_v", "to_out.0")]


def key_map() -> dict[str, str]:
    """What comfy.utils.unet_to_diffusers returns: diffusers weight key to ComfyUI weight key."""
    return {f"{DIFF_PREFIX[i]}.{leaf}.weight": f"{COMFY_PREFIX[i]}.{leaf}.weight" for i in (0, 1) for leaf in LEAVES}


def write_plate(path: str, unet: MockUNet, scale: float = 0.3, seed: int = 0) -> dict[str, torch.Tensor]:
    from safetensors.torch import save_file

    g = torch.Generator().manual_seed(seed)
    sd = {}
    for i in (0, 1):
        for leaf in LEAVES:
            lin = unet.get_submodule(f"{COMFY_PREFIX[i]}.{leaf}")
            sd[f"{DIFF_PREFIX[i]}.{leaf}"] = (torch.rand(2, lin.in_features // 2, generator=g) - 0.5) * 2 * scale
    save_file(sd, path)
    return sd


def snapshot(m: nn.Module) -> dict[str, torch.Tensor]:
    return {k: v.detach().clone() for k, v in m.state_dict().items()}


def same_weights(a: dict, b: dict) -> bool:
    return a.keys() == b.keys() and all(torch.equal(a[k], b[k]) for k in a)


def hook_count(m: nn.Module) -> int:
    return sum(len(x._forward_pre_hooks) for x in m.modules())


class FakeBaseModel:
    """Plays comfy.model_base.BaseModel: apply_model runs the APPLY_MODEL wrappers around the UNet call."""

    def __init__(self, unet: nn.Module) -> None:
        self.diffusion_model = unet
        self.model_config = types.SimpleNamespace(unet_config={"num_res_blocks": [1, 1]})

    def apply_model(self, wrappers, x, ctx):
        return FakeExecutor(self, wrappers, 0)(x, ctx)


class FakeExecutor:
    """Plays comfy.patcher_extension.WrapperExecutor: calling it runs the next wrapper, then the UNet."""

    def __init__(self, base: FakeBaseModel, wrappers: list, idx: int) -> None:
        self.class_obj, self.wrappers, self.idx = base, wrappers, idx

    def __call__(self, *args):
        if self.idx == len(self.wrappers):
            return self.class_obj.diffusion_model(*args)
        return self.wrappers[self.idx](FakeExecutor(self.class_obj, self.wrappers, self.idx + 1), *args)


class FakePatcher:
    """Plays comfy.model_patcher.ModelPatcher: clones share the model, wrappers belong to each clone."""

    def __init__(self, base: FakeBaseModel, wrappers: dict | None = None) -> None:
        self.model = base
        self.wrappers = wrappers or {}

    def clone(self):
        return FakePatcher(self.model, {k: {k1: list(v1) for k1, v1 in v.items()} for k, v in self.wrappers.items()})

    def get_model_object(self, name: str):
        return getattr(self.model, name)

    def add_wrapper_with_key(self, kind, key, fn) -> None:
        self.wrappers.setdefault(kind, {}).setdefault(key, []).append(fn)

    def __call__(self, x, ctx):
        ws = [w for lst in self.wrappers.get("apply_model", {}).values() for w in lst]
        return self.model.apply_model(ws, x, ctx)


# ------------------------------------------------------------------------------------------- tests


def test_strides() -> None:
    assert plate_strides(320) == [32, 1]
    assert plate_strides(640) == [64, 1]
    assert plate_strides(1024) == [64, 1]
    assert plate_strides(2048) == [64, 1]
    assert plate_strides(96) == [16, 1]


def test_butterfly_is_a_rotation() -> None:
    torch.manual_seed(0)
    n = 160
    th = torch.randn(2, n // 2)
    st = plate_strides(n)
    x = torch.randn(5, n)
    y = butterfly(x, th.cos(), th.sin(), st)
    assert torch.allclose(x.norm(dim=-1), y.norm(dim=-1), atol=1e-5)
    m = butterfly(torch.eye(n), th.cos(), th.sin(), st)
    assert torch.allclose(m @ m.T, torch.eye(n), atol=1e-5)
    z = butterfly(torch.zeros(2, n), th.cos(), th.sin(), st)
    assert torch.equal(z, torch.zeros(2, n))
    ident = butterfly(x, torch.ones(2, n // 2), torch.zeros(2, n // 2), st)
    assert torch.equal(ident, x)


def test_butterfly_matches_training_formula() -> None:
    """Same math as experiments/image_cartridge/train.py plate(): cos and sin of the angles reshaped per stage."""
    torch.manual_seed(1)
    n = 640
    th = torch.randn(2, n // 2)
    x = torch.randn(3, n)
    ref = x
    for k, t in enumerate(plate_strides(n)):
        v = ref.reshape(3, n // (2 * t), 2, t)
        a, b = v[..., 0, :], v[..., 1, :]
        c, s = torch.cos(th[k].reshape(n // (2 * t), t)), torch.sin(th[k].reshape(n // (2 * t), t))
        ref = torch.stack((c * a - s * b, s * a + c * b), dim=-2).reshape(3, n)
    assert torch.equal(butterfly(x, th.cos(), th.sin(), plate_strides(n)), ref)


def test_wrapper_is_scoped_and_mutation_free() -> None:
    torch.manual_seed(2)
    unet = MockUNet().eval()
    with tempfile.TemporaryDirectory() as d:
        sd = write_plate(os.path.join(d, "p.safetensors"), unet)
        plate = Plate.load(os.path.join(d, "p.safetensors")).remap({k[:-7]: v[:-7] for k, v in key_map().items()})
    assert plate.check(unet) == 16
    x, ctx = torch.randn(2, 7, 64), torch.randn(2, 5, 96)
    before = snapshot(unet)
    with torch.no_grad():
        base_out = unet(x, ctx)
        base = FakePatcher(FakeBaseModel(unet))
        plated = base.clone()
        plated.add_wrapper_with_key("apply_model", "ectoquant_plate", plate.apply_model_wrapper)
        y_base1 = base(x, ctx)
        y_plate = plated(x, ctx)
        assert hook_count(unet) == 0, "hooks left on the UNet after a plated call"
        y_base2 = base(x, ctx)

        # reference: rotate every target input by hand, through module replacement
        ref = MockUNet().eval()
        ref.load_state_dict(unet.state_dict())
        for i in (0, 1):
            for leaf in LEAVES:
                name = f"{COMFY_PREFIX[i]}.{leaf}"
                lin = ref.get_submodule(name)
                th = sd[f"{DIFF_PREFIX[i]}.{leaf}"]
                lin.register_forward_pre_hook(lambda m, a, th=th: (butterfly(a[0].float(), th.cos(), th.sin(), plate_strides(m.in_features)).to(a[0].dtype),))
        y_ref = ref(x, ctx)
    assert torch.equal(y_base1, base_out) and torch.equal(y_base2, base_out), "the base branch changed"
    assert not torch.allclose(y_plate, base_out, atol=1e-4), "the plate had no effect"
    assert torch.allclose(y_plate, y_ref, atol=1e-6), "plated output differs from the hand-rotated reference"
    assert plate.calls == 16
    assert same_weights(before, snapshot(unet)), "a weight was written"


def test_hooks_removed_on_error() -> None:
    unet = MockUNet()
    with tempfile.TemporaryDirectory() as d:
        write_plate(os.path.join(d, "p.safetensors"), unet)
        plate = Plate.load(os.path.join(d, "p.safetensors")).remap({k[:-7]: v[:-7] for k, v in key_map().items()})

    class Boom:
        class_obj = FakeBaseModel(unet)

        def __call__(self, *a):
            assert hook_count(unet) == 16
            raise RuntimeError("boom")

    try:
        plate.apply_model_wrapper(Boom(), None)
    except RuntimeError:
        pass
    assert hook_count(unet) == 0


def test_wrong_model_is_refused() -> None:
    unet = MockUNet()
    with tempfile.TemporaryDirectory() as d:
        write_plate(os.path.join(d, "p.safetensors"), unet)
        plate = Plate.load(os.path.join(d, "p.safetensors"))
    try:
        plate.check(unet)  # diffusers names, not remapped: nothing resolves
        raise AssertionError("expected a refusal")
    except ValueError as e:
        assert "does not fit" in str(e)
    small = MockUNet()
    small.input_blocks[0][1].transformer_blocks[0].attn1.to_q = nn.Linear(32, 64)
    remapped = plate.remap({k[:-7]: v[:-7] for k, v in key_map().items()})
    try:
        remapped.check(small)
        raise AssertionError("expected a width refusal")
    except ValueError as e:
        assert "in_features" in str(e)


def test_node_with_stubbed_comfy() -> None:
    torch.manual_seed(3)
    unet = MockUNet().eval()
    with tempfile.TemporaryDirectory() as d:
        write_plate(os.path.join(d, "plate.safetensors"), unet)
        install_stubs(key_map(), d)
        import importlib

        import comfyui_ectoquant_plate.nodes

        nodes = importlib.reload(comfyui_ectoquant_plate.nodes)
        assert nodes.FOLDER in sys.modules["folder_paths"].folder_names_and_paths
        node_cls = nodes.NODE_CLASS_MAPPINGS["EctoQuantPlate"]
        assert "plate.safetensors" in node_cls.INPUT_TYPES()["required"]["plate_name"][0]
        base = FakePatcher(FakeBaseModel(unet))
        before = snapshot(unet)
        (plated,) = node_cls().apply(base, "plate.safetensors", 1.0)
        (same,) = node_cls().apply(base, "plate.safetensors", 0.0)
    assert plated is not base and same is base
    assert base.wrappers == {} and len(plated.wrappers["apply_model"]["ectoquant_plate"]) == 1
    x, ctx = torch.randn(1, 4, 64), torch.randn(1, 3, 96)
    with torch.no_grad():
        assert not torch.allclose(plated(x, ctx), base(x, ctx), atol=1e-4)
        assert torch.equal(base(x, ctx), unet(x, ctx))
    assert hook_count(unet) == 0 and same_weights(before, snapshot(unet))


def test_repo_plate_file() -> None:
    if not os.path.exists(REPO_PLATE):
        return
    plate = Plate.load(REPO_PLATE)
    assert len(plate.layers) == 560 and plate.num_params() == 785920
    widths = sorted({layer.in_features for layer in plate.layers.values()})
    assert widths == [640, 1280, 2048], widths
    assert all(n.endswith(("to_q", "to_k", "to_v", "to_out.0")) for n in plate.layers)


def main() -> int:
    tests = [(k, v) for k, v in globals().items() if k.startswith("test_") and callable(v)]
    fails = 0
    for name, fn in tests:
        try:
            fn()
            print(f"[PASS] {name}")
        except Exception as e:  # noqa: BLE001
            fails += 1
            print(f"[FAIL] {name}: {type(e).__name__}: {e}")
    print(f"{len(tests) - fails}/{len(tests)} passed")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
