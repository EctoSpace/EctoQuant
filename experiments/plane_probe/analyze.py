#!/usr/bin/env python3
"""Plane probe: can a Givens plate buy more task gain per unit of forgetting if its planes are chosen from statistics?

Setting. A plate rotates the input of a frozen linear: y = W R x. To first order R = I + sum_p theta_p G_p, where
plane p = (i, j) has the generator G_p = e_j e_i^T - e_i e_j^T (so a' = a - theta b, b' = b + theta a). Then, exactly:

  task gradient      g_p  = dL/dtheta_p = M_ji - M_ij              with M = W^T (dL/dW)
  local forgetting   Phi  = E|W (R - I) x|^2 = theta^T F theta     with H = W^T W, S = E[x x^T] on general text and
                     F_pq = S_ik H_jl - S_il H_jk - S_jk H_il + S_jl H_ik          for p = (i, j), q = (k, l)
                     F_pp = H_ii S_jj + H_jj S_ii - 2 H_ij S_ij                    (cost of one plane)

A plate that lives in another orthonormal frame Q (x' = Q x, W' = W Q^T) obeys the same formulas with
H' = Q H Q^T, S' = Q S Q^T, M' = Q M Q^T. Frames compared: "had" (random signs then blockwise Hadamard, the frame a
rotated quantizer uses), "orig" (the model's own coordinates) and "pca" (eigenvectors of S; a reference only, because
applying it costs a dense matrix product at run time).

Plane sets compared in each frame, every one with n angles in 2 stages of n/2 disjoint pairs:
  stride    the fixed butterfly, strides (64, 1)
  random    two random perfect matchings
  gain      greedy matching on |g_p| (task signal only)
  gaincost  greedy matching on g_p^2 / F_pp (task signal per unit of forgetting)

Honest scoring. Planes and step directions are chosen from the selection halves (Toyl half a, WikiText train) and
scored on data they never saw (Toyl half b; WikiText test and Python source). The score of a step theta is
  e = (g_heldout . theta) / sqrt(theta^T F_heldout theta)
the first-order task-loss decrease per unit of root forgetting. Two step directions: "grad" (theta = g, what plain
training does first) and "nat" (theta = F^-1 g, what training with the closed-form forgetting penalty does first).
Additive references on the same scale: the full gradient, the full natural gradient (ceiling for any additive
adapter), a rank-1 update with a random input vector (first LoRA step) and an oracle rank-1 update.

Thresholds, fixed before the first run. Baseline = had/stride (today's plate). For one input kind, take the median
over layers of e(orig/gaincost) / e(baseline), nat direction, and the smaller of the two held-out text kinds.
  PASS  >= 1.5   and  e(orig/gaincost) / e(orig/gain) >= 1.2   (the forgetting term adds something over task-only choice)
  KILL  <  1.2   for every input kind: stop, the idea does not hold on this model and task.
A layer-local quadratic is a measurement, not a bound on perplexity. Training arms decide the rest.

  python -B analyze.py --selftest
  python -B analyze.py --work work
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
STRIDES = (64, 1)


def hadamard(n: int) -> torch.Tensor:
    h = torch.ones(1, 1, dtype=torch.float64)
    while h.shape[0] < n:
        h = torch.cat([torch.cat([h, h], 1), torch.cat([h, -h], 1)], 0)
    return h / math.sqrt(n)


def had_frame(n: int, block: int, seed: int) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    signs = (torch.randint(0, 2, (n,), generator=g) * 2 - 1).double()
    return torch.block_diag(*[hadamard(block)] * (n // block)) * signs[None, :]


def stride_pairs(n: int, strides=STRIDES) -> list:
    out = []
    for t in strides:
        idx = torch.arange(n).view(n // (2 * t), 2, t)
        out.append((idx[:, 0, :].reshape(-1), idx[:, 1, :].reshape(-1)))
    return out


def random_pairs(n: int, stages: int, seed: int) -> list:
    g = torch.Generator().manual_seed(seed)
    out = []
    for _ in range(stages):
        p = torch.randperm(n, generator=g)
        out.append((p[: n // 2], p[n // 2:]))
    return out


def greedy_match(score: torch.Tensor, stages: int) -> list:
    """Greedy maximum-weight perfect matchings on a symmetric score matrix; a pair is used in one stage only."""
    n = score.shape[0]
    sc = score.clone()
    sc[torch.ones(n, n, dtype=torch.bool, device=sc.device).tril_()] = -math.inf
    sc[~torch.isfinite(sc)] = -math.inf
    out = []
    for _ in range(stages):
        free = [True] * n
        left = n
        pi, pj = [], []
        while left >= 2:
            idx = torch.tensor([u for u in range(n) if free[u]], device=sc.device)
            m = idx.numel()
            sub = sc[idx[:, None], idx[None, :]].reshape(-1)
            vals, flat = torch.topk(sub, min(m * m, max(200_000, 64 * m)))
            ok = torch.isfinite(vals)
            rows = idx[flat[ok] // m].tolist()
            cols = idx[flat[ok] % m].tolist()
            got = 0
            for u, v in zip(rows, cols):
                if free[u] and free[v]:
                    free[u] = free[v] = False
                    pi.append(u)
                    pj.append(v)
                    got += 1
            left -= 2 * got
            if got == 0:
                break
        rest = [u for u in range(n) if free[u]]
        for u, v in zip(rest[0::2], rest[1::2]):
            pi.append(u)
            pj.append(v)
        i, j = torch.tensor(pi), torch.tensor(pj)
        sc[i.to(sc.device), j.to(sc.device)] = -math.inf
        out.append((i, j))
    return out


def quad(H: torch.Tensor, S: torch.Tensor, i: torch.Tensor, j: torch.Tensor) -> torch.Tensor:
    """F for the planes (i[p], j[p]); see the module text."""
    r_i, c_i, r_j, c_j = i[:, None], i[None, :], j[:, None], j[None, :]
    F = S[r_i, c_i] * H[r_j, c_j]
    F -= S[r_i, c_j] * H[r_j, c_i]
    F -= S[r_j, c_i] * H[r_i, c_j]
    F += S[r_j, c_j] * H[r_i, c_i]
    return F


def plane_cost(H: torch.Tensor, S: torch.Tensor) -> torch.Tensor:
    h, s = H.diagonal(), S.diagonal()
    return h[:, None] * s[None, :] + h[None, :] * s[:, None] - 2 * H * S


def spearman(x: torch.Tensor, y: torch.Tensor) -> float:
    rx, ry = x.argsort().argsort().double(), y.argsort().argsort().double()
    rx, ry = rx - rx.mean(), ry - ry.mean()
    return float((rx * ry).sum() / (rx.norm() * ry.norm() + 1e-300))


def ratio(num: float, den: float) -> float:
    return num / den if den > 0 else float("nan")


def quad_dir(H: torch.Tensor, S: torch.Tensor, v: torch.Tensor, u: torch.Tensor) -> torch.Tensor:
    """F for directed terms K = theta e_v e_u^T (x_v += theta x_u; v == u is a scale): F_pq = H[v_p, v_q] S[u_p, u_q]."""
    return H[v[:, None], v[None, :]] * S[u[:, None], u[None, :]]


def shear_pairs(M: torch.Tensor, Hq: torch.Tensor, Sq: torch.Tensor, stages: int) -> list:
    """Disjoint directed pairs (target v, source u) by greedy matching on M_vu^2 / (H_vv S_uu)."""
    D = M * M / (Hq.diagonal()[:, None] * Sq.diagonal()[None, :])
    out = []
    for i, j in greedy_match(torch.maximum(D, D.T), stages):
        fwd = (D[i.to(D.device), j.to(D.device)] >= D[j.to(D.device), i.to(D.device)]).cpu()
        out.append((torch.where(fwd, i, j), torch.where(fwd, j, i)))
    return out


def eval_set(pairs: list, mode: str, Hq, Ss, held: dict, GA, GB, dev) -> dict:
    """mode rot: planes (i, j), GA and GB are M^T - M. mode dir: directed terms (v, u), GA and GB are M."""
    q = quad if mode == "rot" else quad_dir
    i = torch.cat([p[0] for p in pairs]).to(dev)
    j = torch.cat([p[1] for p in pairs]).to(dev)
    gs, ge = GA[i, j], GB[i, j]
    F = q(Hq, Ss, i, j)
    fd = F.diagonal().clone()
    F.diagonal().add_(1e-9 * fd.mean())
    nat = torch.linalg.solve(F, gs)
    steps = {"grad": gs, "nat": nat}
    r = {"params": int(i.numel()), "mean_cost": float(fd.mean()), "median_cost": float(fd.median()), "gain_sq_sel": float((gs * gs).sum()),
         "gain_heldout": float((gs * ge).sum()), "e_in_nat": float((gs * nat).sum().clamp_min(0).sqrt())}
    for k, th in steps.items():
        r[f"ang_{k}"] = float((ge * th).sum() / th.norm())
    del F
    for name, Sd in held.items():
        Fd = q(Hq, Sd, i, j)
        for k, th in steps.items():
            r[f"e_{name}_{k}"] = float((ge * th).sum() / (th @ (Fd @ th)).clamp_min(1e-300).sqrt())
        del Fd
    return r


def describe(Hq, Sq, gA, seed: int, dev) -> dict:
    n = Hq.shape[0]
    g = torch.Generator(device=dev).manual_seed(seed)
    i = torch.randint(0, n, (1_000_000,), generator=g, device=dev)
    j = torch.randint(0, n, (1_000_000,), generator=g, device=dev)
    keep = i != j
    i, j = i[keep], j[keep]
    h, s = Hq.diagonal(), Sq.diagonal()
    f = h[i] * s[j] + h[j] * s[i] - 2 * Hq[i, j] * Sq[i, j]
    q = torch.quantile(f, torch.tensor([0.01, 0.1, 0.5, 0.9, 0.99], dtype=f.dtype, device=dev))
    return {"cost_p01_over_p50": float(q[0] / q[2]), "cost_p10_over_p50": float(q[1] / q[2]), "cost_p90_over_p50": float(q[3] / q[2]),
            "cost_p99_over_p50": float(q[4] / q[2]), "spearman_gain2_cost": spearman(gA[i, j] ** 2, f),
            "energy_max_over_median": float(s.max() / s.median()), "energy_top1pct_share": float(s.topk(max(1, n // 100)).values.sum() / s.sum())}


def references(W, H, MA, MB, GrA, GrB, lam, V, held: dict, seed: int) -> dict:
    """First-order scores of other update families on the same scale as the plates (selection half in, held-out half scored).

    add_*  additive dW = D: plain gradient, natural gradient (ceiling of every additive adapter), best rank r
    in_*   input-side dW = W K with any K (a map applied to the input vector before the frozen weight): ceiling and best rank r
    rot    dW = W K with K antisymmetric: ceiling of every rotation adapter, all n(n-1)/2 planes free
    lora1  rank 1 with a random input vector, the first step of a plain LoRA
    """
    m, n = GrA.shape

    def score(D, Sd):
        return float((GrB * D).sum() / ((D @ Sd) * D).sum().clamp_min(1e-300).sqrt())

    Sih = (V / lam.sqrt()) @ V.T
    eye = torch.eye(n, dtype=torch.float64, device=H.device)
    cands = {"add_grad": GrA}
    for tag, G in (("add", GrA), ("in", W @ torch.linalg.solve(H + 1e-6 * H.diagonal().mean() * eye, MA))):
        Y = G @ Sih
        cands[f"{tag}_nat"] = Y @ Sih
        if m <= n:
            U = torch.linalg.eigh(Y @ Y.T)[1].flip(1)
            for r in (1, 4, 16):
                cands[f"{tag}_r{r}"] = (U[:, :r] @ (U[:, :r].T @ Y)) @ Sih
        else:
            U = torch.linalg.eigh(Y.T @ Y)[1].flip(1)
            for r in (1, 4, 16):
                cands[f"{tag}_r{r}"] = ((Y @ U[:, :r]) @ U[:, :r].T) @ Sih
        del Y, U
    out = {f"{k}_{name}": score(D, Sd) for k, D in cands.items() for name, Sd in held.items()}
    del cands

    d, U = torch.linalg.eigh(Sih @ H @ Sih)
    X = Sih @ U
    del U, Sih
    Kt = (X.T @ (MA - MA.T) @ X) / (d[:, None] + d[None, :] + 1e-9 * d.max())
    K = X @ Kt @ X.T
    del Kt, X
    HK = H @ K
    for name, Sd in held.items():
        out[f"rot_{name}"] = float((MB * K).sum() / ((K * (HK @ Sd)).sum()).clamp_min(1e-300).sqrt())
    del K, HK

    g = torch.Generator().manual_seed(seed)
    rnd = torch.randn(32, n, generator=g, dtype=torch.float64).to(GrA.device)
    for name, Sd in held.items():
        vals = []
        for a in rnd:
            b = GrA @ a
            vals.append(float((b @ (GrB @ a)) / ((b @ b) * (a @ (Sd @ a))).clamp_min(1e-300).sqrt()))
        out[f"lora1_{name}"] = sum(vals) / len(vals)
    return out


def analyze_linear(path: Path, a, dev) -> dict:
    d = torch.load(path)
    W = d["W"].to(dev).double()
    n = W.shape[1]
    H = W.T @ W
    Swa = d["sig_wa"].to(dev).double()
    Ss = Swa + a.rho * Swa.diagonal().mean() * torch.eye(n, dtype=torch.float64, device=dev)
    held0 = {"wb": d["sig_wb"].to(dev).double(), "py": d["sig_py"].to(dev).double()}
    GrA, GrB = d["gr_a"].to(dev).double(), d["gr_b"].to(dev).double()
    MA, MB = W.T @ GrA, W.T @ GrB
    lam, V = torch.linalg.eigh(Ss)
    dt = d["dtask"].to(dev).double()
    sw = Swa.diagonal()
    res = {"n": n, "m": W.shape[0], "loss_a": d["loss_a"], "loss_b": d["loss_b"],
           "coord": {"spearman_task_vs_general_energy": spearman(dt, sw), "effective_rank_general": float(Swa.trace() ** 2 / (Swa * Swa).sum()),
                     "effective_rank_over_n": float(Swa.trace() ** 2 / (Swa * Swa).sum()) / n},
           "refs": references(W, H, MA, MB, GrA, GrB, lam, V, held0, a.seed), "frames": {}}
    del W, Swa, GrA, GrB
    torch.cuda.empty_cache()
    frames = [("orig", None), ("had", had_frame(n, a.block, a.seed).to(dev))]
    if not a.no_pca:
        frames.append(("pca", V.T.contiguous()))
    for fname, Q in frames:
        tf = (lambda X: X) if Q is None else (lambda X: Q @ X @ Q.T)
        Hq, Sq = tf(H), tf(Ss)
        held = {k: tf(v) for k, v in held0.items()}
        MAq, MBq = tf(MA), tf(MB)
        gA, gB = MAq.T - MAq, MBq.T - MBq
        fr = {"describe": describe(Hq, Sq, gA, a.seed, dev), "sets": {}}
        cost = plane_cost(Hq, Sq)
        sets = {"stride": stride_pairs(n), "random": random_pairs(n, len(STRIDES), a.seed + 1)}
        sets["gain"] = greedy_match(gA.abs(), len(STRIDES))
        sets["gaincost"] = greedy_match(gA * gA / (cost + 1e-12 * cost.mean()), len(STRIDES))
        del cost
        for sname, pairs in sets.items():
            fr["sets"][sname] = eval_set(pairs, "rot", Hq, Sq, held, gA, gB, dev)
        del gA, gB
        ar = torch.arange(n)
        fr["sets"]["scale"] = eval_set([(ar, ar)], "dir", Hq, Sq, held, MAq, MBq, dev)
        fr["sets"]["shear"] = eval_set(shear_pairs(MAq, Hq, Sq, len(STRIDES)), "dir", Hq, Sq, held, MAq, MBq, dev)
        del MAq, MBq
        res["frames"][fname] = fr
        del Hq, Sq, held
        torch.cuda.empty_cache()
    return res


METRICS = ("e_wb_grad", "e_py_grad", "e_wb_nat", "e_py_nat")
REFS = ("lora1", "add_grad", "add_r1", "add_r4", "add_r16", "add_nat", "in_r1", "in_r4", "in_r16", "in_nat", "rot")


def median(v: list) -> float:
    v = sorted(x for x in v if x == x)
    if not v:
        return float("nan")
    return v[len(v) // 2] if len(v) % 2 else (v[len(v) // 2 - 1] + v[len(v) // 2]) / 2


def report(all_res: dict) -> None:
    for name, r in all_res.items():
        base = r["frames"]["had"]["sets"]["stride"]
        c = r["coord"]
        print(f"\n=== {name}  in {r['n']} out {r['m']}  Toyl loss {r['loss_a']:.3f}/{r['loss_b']:.3f}  "
              f"task-vs-general energy rank corr {c['spearman_task_vs_general_energy']:+.2f}  eff. rank {c['effective_rank_general']:.1f}")
        for fname, fr in r["frames"].items():
            ds = fr["describe"]
            print(f"  {fname:5s} plane cost p01/p10/p90/p99 over median: {ds['cost_p01_over_p50']:.3g} / {ds['cost_p10_over_p50']:.3g} / "
                  f"{ds['cost_p90_over_p50']:.3g} / {ds['cost_p99_over_p50']:.3g}   rank corr gain^2 vs cost {ds['spearman_gain2_cost']:+.2f}   "
                  f"energy max/median {ds['energy_max_over_median']:.3g}")
        print(f"  {'frame/set':16s} " + " ".join(f"{m[2:]:>9s}" for m in METRICS) + "   (ratio to had/stride; raw baseline below)")
        for fname, fr in r["frames"].items():
            for sname, s in fr["sets"].items():
                print(f"  {fname + '/' + sname:16s} " + " ".join(f"{ratio(s[m], base[m]):9.2f}" for m in METRICS))
        print(f"  {'raw had/stride':16s} " + " ".join(f"{base[m]:9.3g}" for m in METRICS))
        print("  references, ratio to had/stride nat (wb, py): " + "  ".join(
            f"{ref} {ratio(r['refs'][ref + '_wb'], base['e_wb_nat']):.1f}/{ratio(r['refs'][ref + '_py'], base['e_py_nat']):.1f}" for ref in REFS))

    kinds = [k for k in ("q", "o", "up", "down") if any(n.split("_", 1)[1] == k for n in all_res)]
    rows = [f"{f}/{s}" for f in ("had", "orig", "pca") for s in ("stride", "random", "gain", "gaincost", "scale", "shear")] + list(REFS)
    for t, label in (("wb", "held-out WikiText"), ("py", "Python source")):
        print(f"\n=== median over layers of e / e(had/stride), nat step, forgetting scored on {label}")
        print(f"  {'family':16s} " + " ".join(f"{k:>8s}" for k in kinds))
        for row in rows:
            vals = []
            for kind in kinds:
                rs = [r for n, r in all_res.items() if n.split("_", 1)[1] == kind]
                if "/" in row:
                    f, s = row.split("/")
                    if any(f not in r["frames"] for r in rs):
                        vals.append(float("nan"))
                        continue
                    vals.append(median([ratio(r["frames"][f]["sets"][s][f"e_{t}_nat"], r["frames"]["had"]["sets"]["stride"][f"e_{t}_nat"]) for r in rs]))
                else:
                    vals.append(median([ratio(r["refs"][f"{row}_{t}"], r["frames"]["had"]["sets"]["stride"][f"e_{t}_nat"]) for r in rs]))
            print(f"  {row:16s} " + " ".join(f"{v:8.2f}" for v in vals))

    print("\n=== verdict on the pre-registered test (median over layers; nat step; worse of the two held-out text kinds)")
    best = 0.0
    for kind in kinds:
        rs = [r for n, r in all_res.items() if n.split("_", 1)[1] == kind]

        def med(fa, sa, fb, sb, step="nat"):
            return median([min(ratio(r["frames"][fa]["sets"][sa][f"e_{t}_{step}"], r["frames"][fb]["sets"][sb][f"e_{t}_{step}"]) for t in ("wb", "py")) for r in rs])

        main, over_gain = med("orig", "gaincost", "had", "stride"), med("orig", "gaincost", "orig", "gain")
        best = max(best, main if over_gain >= 1.2 else min(main, 1.49))
        print(f"  {kind:5s} orig/gaincost vs had/stride {main:.2f}   vs orig/gain {over_gain:.2f}   had/gain vs had/stride {med('had', 'gain', 'had', 'stride'):.2f}")
    print("  RESULT:", "PASS" if best >= 1.5 else ("KILL" if best < 1.2 else "NOT PASSED: the gain comes from the task-only choice, the forgetting term and the frame add nothing"))


def selftest() -> int:
    torch.manual_seed(0)
    m, n, N = 24, 64, 20000
    W = torch.randn(m, n, dtype=torch.float64)
    X = torch.randn(N, n, dtype=torch.float64) @ torch.randn(n, n, dtype=torch.float64) * torch.logspace(-1, 1, n, dtype=torch.float64)
    Y = torch.randn(N, m, dtype=torch.float64)
    H, S = W.T @ W, X.T @ X / N
    Gr = (X @ W.T - Y).T @ X / N
    M = W.T @ Gr

    def plate(pairs, thetas):
        R = torch.eye(n, dtype=torch.float64)
        for (i, j), th in zip(pairs, thetas):
            St = torch.eye(n, dtype=torch.float64)
            St[i, i], St[j, j], St[i, j], St[j, i] = th.cos(), th.cos(), -th.sin(), th.sin()
            R = St @ R
        return R

    def loss(Wr):
        return 0.5 * ((X @ Wr.T - Y) ** 2).sum() / N

    bad = 0
    for label, Q in (("orig", torch.eye(n, dtype=torch.float64)), ("had", had_frame(n, 32, 5))):
        Hq, Sq, Mq = Q @ H @ Q.T, Q @ S @ Q.T, Q @ M @ Q.T
        g = Mq.T - Mq
        for sname, pairs in (("stride", stride_pairs(n, (8, 1))), ("matched", greedy_match(g * g / plane_cost(Hq, Sq), 2))):
            i, j = torch.cat([p[0] for p in pairs]), torch.cat([p[1] for p in pairs])
            if any(len(set(p[0].tolist()) | set(p[1].tolist())) != n for p in pairs) or len({(min(u, v), max(u, v)) for u, v in zip(i.tolist(), j.tolist())}) != n:
                bad += 1
                print(label, sname, "is not two disjoint perfect matchings")
            th = 1e-4 * torch.randn(n, dtype=torch.float64)
            R = Q.T @ plate(pairs, th.view(2, n // 2)) @ Q
            phi = ((X @ (R - torch.eye(n, dtype=torch.float64)).T @ W.T) ** 2).sum() / N
            pred = th @ (quad(Hq, Sq, i, j) @ th)
            dl = loss(W @ R) - loss(W)
            e1, e2 = abs(float(phi / pred) - 1), abs(float(dl / (g[i, j] @ th)) - 1)
            ok = e1 < 1e-2 and e2 < 1e-2
            bad += not ok
            print(f"{label}/{sname}: forgetting formula rel. error {e1:.1e}, gradient formula rel. error {e2:.1e} {'ok' if ok else 'FAIL'}")
    Rb = plate(stride_pairs(n, (8, 1)), torch.randn(2, n // 2, dtype=torch.float64))
    e3 = float((Rb @ Rb.T - torch.eye(n, dtype=torch.float64)).abs().max())
    bad += e3 > 1e-12
    print(f"plate is orthogonal to {e3:.1e}; identity at zero angles: {bool(torch.equal(plate(stride_pairs(n, (8, 1)), torch.zeros(2, n // 2, dtype=torch.float64)), torch.eye(n, dtype=torch.float64)))}")
    print("selftest passed" if not bad else f"selftest FAILED ({bad})")
    return 1 if bad else 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--work", default=str(HERE / "work"))
    ap.add_argument("--only", default="", help="comma list of name fragments, e.g. L09 or down")
    ap.add_argument("--rho", type=float, default=0.1, help="isotropic floor added to the selection covariance, as a share of its mean diagonal")
    ap.add_argument("--block", type=int, default=1024)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--no-pca", action="store_true")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--report-only", action="store_true")
    a = ap.parse_args()
    if a.selftest:
        return selftest()
    out = Path(a.work) / f"analysis_rho{a.rho:g}.json"
    if a.report_only:
        report(json.loads(out.read_text(encoding="utf-8")))
        return 0
    files = sorted((Path(a.work) / "stats").glob("*.pt"))
    if a.only:
        files = [f for f in files if any(s in f.stem for s in a.only.split(","))]
    all_res = json.loads(out.read_text(encoding="utf-8")) if out.is_file() else {}
    for f in files:
        t = time.time()
        with torch.no_grad():
            all_res[f.stem] = analyze_linear(f, a, a.device)
        out.write_text(json.dumps(all_res, indent=1), encoding="utf-8")
        print(f"{f.stem}: {time.time() - t:.0f} s, peak VRAM {torch.cuda.max_memory_allocated() / 2 ** 30:.1f} GiB", flush=True)
    report(all_res)
    return 0


if __name__ == "__main__":
    sys.exit(main())
