"""Unit test for plate.py: norm preservation, exact identity, dense agreement.

Run: python test_plate.py [--json OUT]   (CPU is enough; uses CUDA too if present)
"""

from __future__ import annotations

import json
import os
import sys
import tempfile

import torch
import torch.nn as nn

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from plate import DEFAULT_STRIDES, Cartridge, butterfly, dense_plate  # noqa: E402

FAILS = []
CHECKS = []


def check(name: str, ok: bool, detail: str = "") -> None:
    print(f"[{'PASS' if ok else 'FAIL'}] {name} {detail}")
    CHECKS.append({"name": name, "ok": bool(ok), "detail": detail})
    if not ok:
        FAILS.append(name)


def main() -> int:
    torch.manual_seed(0)
    strides = DEFAULT_STRIDES
    devices = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])

    for dev in devices:
        d = 2048
        x = torch.randn(3, 7, d, device=dev)
        theta = torch.randn(len(strides), d // 2, device=dev)
        y = butterfly(x, theta, strides)
        rel = ((y.norm(dim=-1) - x.norm(dim=-1)).abs() / x.norm(dim=-1)).max().item()
        check(f"norm preserved fp32 ({dev})", rel < 1e-5, f"max rel err {rel:.2e}")

        x64 = x.double()
        y64 = butterfly(x64, theta, strides).double()
        rel64 = ((y64.norm(dim=-1) - x64.norm(dim=-1)).abs() / x64.norm(dim=-1)).max().item()
        check(f"norm preserved, fp64 input ({dev})", rel64 < 1e-5, f"max rel err {rel64:.2e} (plate math is fp32 by spec)")

        z = torch.zeros(len(strides), d // 2, device=dev)
        check(f"zero angles exact identity fp32 ({dev})", torch.equal(butterfly(x, z, strides), x))
        xb = x.bfloat16()
        check(f"zero angles exact identity bf16 ({dev})", torch.equal(butterfly(xb, z, strides).to(torch.bfloat16), xb))

        inv = butterfly(butterfly(x, theta, strides), torch.zeros_like(theta), strides)
        check(f"zero angles after rotation is identity ({dev})", torch.equal(inv, y))

    # Independent dense construction, small width so the loop builder is quick.
    for d in (256, 2048):
        theta = torch.randn(len(strides), d // 2)
        m = dense_plate(theta, strides)
        x = torch.randn(5, d)
        ref = (x.double() @ m.T).float()
        err = (butterfly(x, theta, strides) - ref).abs().max().item()
        check(f"matches dense pair-indexed rotation d={d}", err < 1e-4, f"max abs err {err:.2e}")
        orth = (m @ m.T - torch.eye(d, dtype=torch.float64)).abs().max().item()
        check(f"dense plate is orthogonal d={d}", orth < 1e-10, f"max err {orth:.2e}")

    # Hook on a real Linear: identity at zero, y = W (M x) + b when trained, grads reach theta.
    for dev in devices:
        lin = nn.Linear(256, 128).to(dev).to(torch.bfloat16)
        for p in lin.parameters():
            p.requires_grad_(False)
        root = nn.Module()
        root.attn = nn.Module()
        root.attn.q_proj = lin
        x = torch.randn(4, 256, device=dev, dtype=torch.bfloat16)
        base = lin(x)
        cart = Cartridge.from_root(root, strides).to(dev)
        n = cart.install(root)
        check(f"hook installed on 1 target ({dev})", n == 1)
        check(f"hook zero angles bit-identical output ({dev})", torch.equal(lin(x), base))
        with torch.no_grad():
            cart.theta[0].normal_(0, 0.3)
        out = lin(x)
        m = dense_plate(cart.theta[0].detach().cpu(), strides)
        xr = (x.float().cpu().double() @ m.T).to(torch.bfloat16).to(dev)
        ref = nn.functional.linear(xr, lin.weight, lin.bias)
        err = (out.float() - ref.float()).abs().max().item()
        check(f"hook computes W(Bx)+b ({dev})", err < 5e-2, f"max abs err {err:.2e} (bf16)")
        out.float().pow(2).mean().backward()
        g = cart.theta[0].grad
        check(f"grad reaches theta, fp32 ({dev})", g is not None and g.dtype == torch.float32 and g.abs().sum().item() > 0)
        with tempfile.TemporaryDirectory() as td:
            path = os.path.join(td, "plate.safetensors")
            cart.save(path)
            back = Cartridge.load(path)
            check(f"save/load round trip ({dev})", torch.equal(back.theta[0], cart.theta[0].detach().cpu()) and back.strides == cart.strides)
        cart.remove()
        check(f"hook removed restores base ({dev})", torch.equal(lin(x), base))

    print(f"\n{'ALL PASSED' if not FAILS else 'FAILED: ' + ', '.join(FAILS)}")
    if "--json" in sys.argv:
        out = sys.argv[sys.argv.index("--json") + 1]
        with open(out, "w", encoding="utf-8") as f:
            json.dump({"passed": len(CHECKS) - len(FAILS), "failed": len(FAILS), "devices": devices, "checks": CHECKS}, f, indent=1)
    return 1 if FAILS else 0


if __name__ == "__main__":
    sys.exit(main())
