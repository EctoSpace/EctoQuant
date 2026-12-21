#!/usr/bin/env python3
"""Dense-plane probe: a rotation inside a small learned subspace, R = I + P^T (T - I) P with P (r x n, orthonormal rows).

Applying it costs 2 r n multiplications per token on the input vector, so r = 2 costs about what a 2-stage butterfly
plate costs. To first order T = I + E with E antisymmetric (r x r), K = P^T E P, and with A = M - M^T, M = W^T dL/dW:

  task gradient   <M, K> = <P A P^T, E> / 2
  forgetting      tr(K^T H K S) = tr(E^T (P H P^T) E (P S P^T))

The best infinitesimal rotation under the forgetting metric solves   H K S + S K H = A   (K antisymmetric).
With S^(-1/2) H S^(-1/2) = U diag(d) U^T and X = S^(-1/2) U this is K = X [ (X^T A X)_ij / (d_i + d_j) ] X^T.

Supports compared (chosen on the selection halves, scored on held-out halves like analyze.py):
  random    r random orthonormal directions
  skew      top invariant subspace of the plain skew gradient A (task signal only; the published gradient-based rule)
  natural   top invariant subspace of the solution K above (task signal per unit of forgetting)
Each support is scored with the plain-gradient step (E = P A P^T) and with the natural step (the equation above
solved inside the subspace). Scores are ratios to today's plate (had/stride, natural step) from analyze.py.

  python -B dense.py --work work
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
RANKS = (2, 4, 8, 32)


def rot_opt(H: torch.Tensor, S: torch.Tensor, A: torch.Tensor) -> torch.Tensor:
    lam, V = torch.linalg.eigh(S)
    Sih = (V / lam.clamp_min(1e-12 * lam.max()).sqrt()) @ V.T
    d, U = torch.linalg.eigh(Sih @ H @ Sih)
    X = Sih @ U
    return X @ ((X.T @ A @ X) / (d[:, None] + d[None, :] + 1e-9 * d.max())) @ X.T


def top_planes(K: torch.Tensor, r: int) -> torch.Tensor:
    """Orthonormal basis (r x n) of the top invariant subspace of an antisymmetric matrix."""
    return torch.linalg.eigh(K.T @ K)[1][:, -r:].T.contiguous()


def analyze_linear(path: Path, a, dev) -> dict:
    d = torch.load(path)
    W = d["W"].to(dev).double()
    n = W.shape[1]
    H = W.T @ W
    Swa = d["sig_wa"].to(dev).double()
    Ss = Swa + a.rho * Swa.diagonal().mean() * torch.eye(n, dtype=torch.float64, device=dev)
    held = {"wb": d["sig_wb"].to(dev).double(), "py": d["sig_py"].to(dev).double()}
    MA, MB = W.T @ d["gr_a"].to(dev).double(), W.T @ d["gr_b"].to(dev).double()
    del W, Swa
    A = MA - MA.T
    Kfull = rot_opt(H, Ss, A)
    g = torch.Generator().manual_seed(a.seed)
    rnd = torch.linalg.qr(torch.randn(n, max(RANKS), generator=g, dtype=torch.float64))[0].T.to(dev)
    eS, eK = torch.linalg.eigh(A.T @ A)[1], torch.linalg.eigh(Kfull.T @ Kfull)[1]
    res = {}
    for r in RANKS:
        for sname, P in (("random", rnd[:r]), ("skew", eS[:, -r:].T.contiguous()), ("natural", eK[:, -r:].T.contiguous())):
            Hr, Sr, Ar = P @ H @ P.T, P @ Ss @ P.T, P @ A @ P.T
            for step, E in (("grad", Ar), ("nat", rot_opt(Hr, Sr, Ar))):
                gain = float(((P @ MB @ P.T) * E).sum())
                res[f"{sname}_r{r}_{step}_ang"] = gain / float(E.norm())
                for t, Sd in held.items():
                    res[f"{sname}_r{r}_{step}_{t}"] = gain / float((E * (Hr @ E @ (P @ Sd @ P.T))).sum().clamp_min(1e-300).sqrt())
    return res


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--work", default=str(HERE / "work"))
    ap.add_argument("--only", default="")
    ap.add_argument("--rho", type=float, default=0.1)
    ap.add_argument("--base-rho", type=float, default=0.1, help="analysis file that supplies the plate baseline")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    base = json.loads((Path(a.work) / f"analysis_rho{a.base_rho:g}.json").read_text(encoding="utf-8"))
    files = sorted((Path(a.work) / "stats").glob("*.pt"))
    if a.only:
        files = [f for f in files if any(s in f.stem for s in a.only.split(","))]
    out = Path(a.work) / f"dense_rho{a.rho:g}.json"
    all_res = json.loads(out.read_text(encoding="utf-8")) if out.is_file() else {}
    for f in files:
        t = time.time()
        with torch.no_grad():
            all_res[f.stem] = analyze_linear(f, a, a.device)
        out.write_text(json.dumps(all_res, indent=1), encoding="utf-8")
        print(f"{f.stem}: {time.time() - t:.0f} s", flush=True)
        torch.cuda.empty_cache()

    def med(v):
        v = sorted(v)
        return v[len(v) // 2] if len(v) % 2 else (v[len(v) // 2 - 1] + v[len(v) // 2]) / 2

    kinds = [k for k in ("q", "o", "up", "down") if any(n.split("_", 1)[1] == k for n in all_res)]
    for t, label in (("wb", "held-out WikiText"), ("py", "Python source")):
        print(f"\n=== median over layers of e / e(had/stride plate, nat step), forgetting scored on {label}")
        print(f"  {'support r step':22s} " + " ".join(f"{k:>8s}" for k in kinds))
        for r in RANKS:
            for sname in ("random", "skew", "natural"):
                for step in ("grad", "nat"):
                    vals = [med([res[f"{sname}_r{r}_{step}_{t}"] / base[n]["frames"]["had"]["sets"]["stride"][f"e_{t}_nat"]
                                 for n, res in all_res.items() if n.split("_", 1)[1] == k and n in base]) for k in kinds]
                    print(f"  {sname + ' r' + str(r) + ' ' + step:22s} " + " ".join(f"{v:8.2f}" for v in vals))
    print("\n=== held-out task gain per unit rotation angle, natural support over skew support (above 1: natural needs smaller angles)")
    print(f"  {'r step':22s} " + " ".join(f"{k:>8s}" for k in kinds))
    for r in RANKS:
        for step in ("grad", "nat"):
            vals = [med([res[f"natural_r{r}_{step}_ang"] / res[f"skew_r{r}_{step}_ang"] for n, res in all_res.items() if n.split("_", 1)[1] == k]) for k in kinds]
            print(f"  {'r' + str(r) + ' ' + step:22s} " + " ".join(f"{v:8.2f}" for v in vals))
    return 0


if __name__ == "__main__":
    sys.exit(main())
