#!/usr/bin/env python3
"""Parts 0 and 1: re-compress the MLP weights of layers 12 to 15 and measure held-out output error.

Reference ("truth") is the dequantized 4-bit `.ecqf` weight in the unrotated input space, W_eff = Wq B H S (spec
section 5; theta is 0 in the shipped base). Nothing is compared against dense BF16.

Part 0 (naive control): plain truncated SVD of W_eff at the rank whose FP16 factors cost 2.5 bits/weight
(r = floor(2.5 mn / (16 (m + n))) = 618 for 17408 x 5120), no residual. Also checks that the singular values of the
stored (Hadamard-rotated) Wq and of W_eff are the same, i.e. the rotation cannot make the weight low-rank.

Part 1 (Test B): W = W_sct + R. W_sct = U V is the activation-weighted rank-r core minimizing ||(W - UV) X^T|| on the
12 calibration sequences, with H = X^T X + lam I (lam = 1 percent of mean diag(X^T X), needed because 1536 tokens
leave H rank deficient). gate/up (in 5120 < out) use the input side: L = chol(H), top-r eigvecs V_r of (WL)^T(WL),
U = W L V_r, V = V_r^T L^-1. down (in 17408 > out) uses the output side, never forming the 17408^2 H: top-r eigvecs
U_r of W H W^T = (W X^T)(X W^T) + lam W W^T, U = U_r, V = U_r^T W. Both give the same optimum. Factors stored FP16 or
4-bit (MLX affine, g128, g64 for the r=64 left factor, columns balanced first). The residual is rotated into the
format's stored domain (Rademacher signs of that module + blockwise Hadamard B=1024), quantized with MLX's affine
round-to-nearest quantizer (mx.quantize: per-group min/max, f16 scale and bias), dequantized and rotated back.

Metrics on the 4 held-out sequences (512 tokens): per matrix and for the whole MLP block
down(silu(gate x) * up x) with all three matrices replaced. Gate (fixed before running): the MLP block output,
pooled over all held-out tokens, worst of the 4 layers, must reach cos >= 0.990 and rel L2 <= 0.14. Per-token means
and pooled-without-position-0 are reported beside it.

  python3 -B experiments/sct_probe/compress.py
"""

from __future__ import annotations

import json
import math
import time

import mlx.core as mx
import numpy as np
from scipy.linalg import cholesky, eigh, solve_triangular

import common as C
import reference_runner as rr

RANKS = (64, 128, 256)
LAM_FRAC = 0.01
CAL = [0, 1, 2, 3, 4, 5, 8, 9, 10, 11, 12, 13]
HO = [6, 7, 14, 15]


def configs(r0: int) -> list[dict]:
    out = [{"id": f"P0_svd_plain_r{r0}", "part": 0, "core": "plain", "rank": r0, "fstore": "fp16", "rbits": 0, "rgroup": 0},
           {"id": f"P0_svd_actw_r{r0}", "part": 0, "core": "actw", "rank": r0, "fstore": "fp16", "rbits": 0, "rgroup": 0}]
    for b, g in ((2, 64), (2, 128), (3, 128)):
        out.append({"id": f"ctl_rtn{b}_g{g}", "part": 1, "core": None, "rank": 0, "fstore": None, "rbits": b, "rgroup": g})
    for r in RANKS:
        for fs in ("fp16", "q4"):
            for g in (64, 128):
                out.append({"id": f"sct_r{r}_{fs}_res2_g{g}", "part": 1, "core": "actw", "rank": r, "fstore": fs, "rbits": 2, "rgroup": g})
    out.append({"id": "sct_r128_fp16_res3_g128", "part": 1, "core": "actw", "rank": 128, "fstore": "fp16", "rbits": 3, "rgroup": 128})
    return out


def bpw(cfg: dict, m: int, n: int) -> float:
    b = 0.0
    r = cfg["rank"]
    if r:
        if cfg["fstore"] == "fp16":
            b += 16.0 * r * (m + n) / (m * n)
        else:
            gu = 128 if r >= 128 else 64
            b += (r * n * (4 + 32 / 128) + m * r * (4 + 32 / gu)) / (m * n)
    if cfg["rbits"]:
        b += cfg["rbits"] + 32.0 / cfg["rgroup"]
    return b


class Decomp:
    """Eigen-decomposition behind the plain and activation-weighted rank-r cores of one matrix."""

    def __init__(self, W: np.ndarray, Xc: np.ndarray | None) -> None:
        m, n = W.shape
        self.W = W
        self.input_side = n <= m
        if Xc is None:
            G = W.T @ W if self.input_side else W @ W.T
            self.L = None
        else:
            XtX_diag = np.einsum("ij,ij->j", Xc, Xc)
            lam = LAM_FRAC * float(XtX_diag.mean())
            if self.input_side:
                Hm = (Xc.T @ Xc).astype(np.float64)
                Hm[np.diag_indices_from(Hm)] += lam
                self.L = cholesky(Hm, lower=True).astype(np.float32)
                self.M = W @ self.L
                G = self.M.T @ self.M
            else:
                Y = W @ Xc.T
                G = Y @ Y.T + lam * (W @ W.T)
                self.L = None
        ev, vec = eigh(G.astype(np.float64), driver="evd")
        self.ev = ev[::-1].copy()
        self.vec = vec[:, ::-1].astype(np.float32)

    def factors(self, r: int) -> tuple[np.ndarray, np.ndarray]:
        V = self.vec[:, :r]
        if self.input_side:
            if self.L is None:
                return self.W @ V, V.T.copy()
            return self.M @ V, solve_triangular(self.L.astype(np.float64), V.astype(np.float64), trans="T", lower=True).T.astype(np.float32)
        return V.copy(), V.T @ self.W


def q_roundtrip(a: np.ndarray, bits: int, group: int) -> np.ndarray:
    q = mx.quantize(mx.array(a), group_size=group, bits=bits)
    return np.array(mx.dequantize(*q, group_size=group, bits=bits))


def store_factors(U: np.ndarray, V: np.ndarray, fs: str) -> tuple[np.ndarray, np.ndarray]:
    if fs == "fp16":
        return U.astype(np.float16).astype(np.float32), V.astype(np.float16).astype(np.float32)
    s = np.sqrt(np.linalg.norm(U, axis=0) / np.maximum(np.linalg.norm(V, axis=1), 1e-30))
    U, V = U / s[None, :], V * s[:, None]
    r = U.shape[1]
    return q_roundtrip(U, 4, 128 if r >= 128 else 64), q_roundtrip(V, 4, 128)


def metrics(Y: mx.array, Yh: mx.array, seq_len: int) -> dict:
    Y = np.array(Y).astype(np.float64)
    Yh = np.array(Yh).astype(np.float64)
    d = Y - Yh
    pooled_cos = float((Y * Yh).sum() / (np.linalg.norm(Y) * np.linalg.norm(Yh)))
    pooled_rel = float(np.linalg.norm(d) / np.linalg.norm(Y))
    tc = (Y * Yh).sum(1) / (np.linalg.norm(Y, axis=1) * np.linalg.norm(Yh, axis=1) + 1e-30)
    tr = np.linalg.norm(d, axis=1) / (np.linalg.norm(Y, axis=1) + 1e-30)
    keep = np.arange(Y.shape[0]) % seq_len != 0
    nz_cos = float((Y[keep] * Yh[keep]).sum() / (np.linalg.norm(Y[keep]) * np.linalg.norm(Yh[keep])))
    nz_rel = float(np.linalg.norm(d[keep]) / np.linalg.norm(Y[keep]))
    pos0_share = float((Y[~keep] ** 2).sum() / (Y ** 2).sum())
    return {"cos": pooled_cos, "rel": pooled_rel, "tok_mean_cos": float(tc.mean()), "tok_mean_rel": float(tr.mean()),
            "cos_no_pos0": nz_cos, "rel_no_pos0": nz_rel, "pos0_energy_share": pos0_share}


def mlp_out(xn: mx.array, Wg: mx.array, Wu: mx.array, Wd: mx.array) -> mx.array:
    a = xn @ Wg.T
    return (a * mx.sigmoid(a) * (xn @ Wu.T)) @ Wd.T


def size_projection(manifest: dict, file_bytes: int) -> dict:
    n_lin, b_lin = 0, 0
    for d in manifest["modules"].values():
        if d.get("type") == "qlinear":
            n_lin += d["out"] * d["in"]
            b_lin += sum(manifest["tensors"][d[k]]["nbytes"] for k in ("qweight", "scales", "zeros"))
    skip = ("rademacher.", ".phase_theta")
    n_all = n_lin
    lin_tensors = {d[k] for d in manifest["modules"].values() if d.get("type") == "qlinear" for k in ("qweight", "scales", "zeros")}
    for name, t in manifest["tensors"].items():
        if name in lin_tensors or any(s in name for s in skip) or name.endswith("weight_scale"):
            continue
        n_all += math.prod(t["shape"])  # i8 embedding counts one parameter per element
    return {"file_bytes": file_bytes, "linear_params": n_lin, "linear_bytes": b_lin, "other_bytes": file_bytes - b_lin,
            "total_params_est": n_all}


def project(sp: dict, b: float) -> tuple[float, float]:
    g27 = (sp["other_bytes"] + sp["linear_params"] * b / 8) / 2**30
    return g27, g27 * 50e9 / sp["total_params_est"]


def main() -> int:
    t_start = time.time()
    w = rr.FileWeights(C.MODEL)
    man = w.manifest
    sp = size_projection(man, C.MODEL.stat().st_size)
    sp["current_bpw_linear"] = sp["linear_bytes"] * 8 / sp["linear_params"]
    m0, n0 = 17408, 5120
    r0 = int(math.floor(2.5 * m0 * n0 / (16 * (m0 + n0))))
    cfgs = configs(r0)
    res = {c["id"]: {"cfg": c, "bpw": bpw(c, m0, n0), "layers": {}} for c in cfgs}
    spectra = {}
    for li in C.TARGET_LAYERS:
        tl = time.time()
        Xin = np.load(C.WORK / f"mlp_in_L{li}.npy")
        Xdn = np.load(C.WORK / f"down_in_L{li}.npy")
        seq = Xin.shape[1]
        xin_c, xin_h = Xin[CAL].reshape(-1, Xin.shape[2]), Xin[HO].reshape(-1, Xin.shape[2])
        xdn_c, xdn_h = Xdn[CAL].reshape(-1, Xdn.shape[2]), Xdn[HO].reshape(-1, Xdn.shape[2])
        Wref, dec, info = {}, {}, {}
        for mname in C.MLP:
            name = f"model.layers.{li}.mlp.{mname}"
            d = man["modules"][name]
            Wq = C.dequant_stored(w, name)
            signs = w.signs(d["in"], d["rademacher_seed"])
            W = C.stored_to_eff(Wq, signs, d["block_size"]).astype(np.float32)
            Wref[mname] = W
            info[mname] = (signs, d["block_size"])
            plain = Decomp(W, None)
            plain_q = Decomp(Wq, None)
            sv_e, sv_q = np.sqrt(np.maximum(plain.ev, 0)), np.sqrt(np.maximum(plain_q.ev, 0))
            e = plain.ev / plain.ev.sum()
            spectra[f"L{li}.{mname}"] = {
                "sv_max_rel_diff_stored_vs_eff": float(np.abs(sv_e - sv_q).max() / sv_e[0]),
                "energy_at_r618": float(e[:r0].sum()), "energy_at_r256": float(e[:256].sum()),
                "rank_for_90pct_energy": int(np.searchsorted(np.cumsum(e), 0.90) + 1),
                "rank_for_99pct_energy": int(np.searchsorted(np.cumsum(e), 0.99) + 1), "min_dim": int(min(W.shape))}
            del plain_q
            Xc = xin_c if mname != "down_proj" else xdn_c
            dec[mname] = {"plain": plain, "actw": Decomp(W, Xc)}
        xin_h_mx, xdn_h_mx = mx.array(xin_h), mx.array(xdn_h)
        Wref_mx = {k: mx.array(v) for k, v in Wref.items()}
        Yref = {"gate_proj": xin_h_mx @ Wref_mx["gate_proj"].T, "up_proj": xin_h_mx @ Wref_mx["up_proj"].T,
                "down_proj": xdn_h_mx @ Wref_mx["down_proj"].T}
        Yblock = mlp_out(xin_h_mx, Wref_mx["gate_proj"], Wref_mx["up_proj"], Wref_mx["down_proj"])
        for c in cfgs:
            hats = {}
            per = {}
            for mname in C.MLP:
                W = Wref[mname]
                core = np.zeros_like(W)
                if c["rank"]:
                    U, V = dec[mname][c["core"]].factors(c["rank"])
                    U, V = store_factors(U, V, c["fstore"])
                    core = U @ V
                Wh = core
                if c["rbits"]:
                    signs, B = info[mname]
                    Rq = q_roundtrip(C.eff_to_stored(W - core, signs, B), c["rbits"], c["rgroup"])
                    Wh = core + C.stored_to_eff(Rq, signs, B)
                hats[mname] = mx.array(Wh.astype(np.float32))
                X = xin_h_mx if mname != "down_proj" else xdn_h_mx
                per[mname] = metrics(Yref[mname], X @ hats[mname].T, seq)
                per[mname]["weight_rel"] = float(np.linalg.norm(Wh - W) / np.linalg.norm(W))
            blk = metrics(Yblock, mlp_out(xin_h_mx, hats["gate_proj"], hats["up_proj"], hats["down_proj"]), seq)
            res[c["id"]]["layers"][li] = {"block": blk, "matrices": per}
            print(f"L{li} {c['id']:28s} bpw {res[c['id']]['bpw']:.3f}  block cos {blk['cos']:.4f} rel {blk['rel']:.4f}  "
                  f"(tok-mean cos {blk['tok_mean_cos']:.4f}, no-pos0 cos {blk['cos_no_pos0']:.4f})", flush=True)
            del hats
        print(f"layer {li} done in {time.time() - tl:.0f} s", flush=True)
    rows = []
    for cid, r in res.items():
        worst_cos = min(r["layers"][li]["block"]["cos"] for li in C.TARGET_LAYERS)
        worst_rel = max(r["layers"][li]["block"]["rel"] for li in C.TARGET_LAYERS)
        worst_tok_cos = min(r["layers"][li]["block"]["tok_mean_cos"] for li in C.TARGET_LAYERS)
        worst_mat_cos = min(m["cos"] for li in C.TARGET_LAYERS for m in r["layers"][li]["matrices"].values())
        worst_mat_rel = max(m["rel"] for li in C.TARGET_LAYERS for m in r["layers"][li]["matrices"].values())
        g27, g50 = project(sp, r["bpw"])
        rows.append({"id": cid, **r["cfg"], "bpw": r["bpw"], "block_cos_worst": worst_cos, "block_rel_worst": worst_rel,
                     "block_tok_mean_cos_worst": worst_tok_cos, "matrix_cos_worst": worst_mat_cos, "matrix_rel_worst": worst_mat_rel,
                     "proj_27b_gib": g27, "proj_50b_gib": g50,
                     "verdict": "PASS" if worst_cos >= C.GATE_COS and worst_rel <= C.GATE_REL else "FAIL"})
    ref27, ref50 = sp["file_bytes"] / 2**30, sp["file_bytes"] / 2**30 * 50e9 / sp["total_params_est"]
    out = {"gate": {"cos_min": C.GATE_COS, "rel_max": C.GATE_REL, "on": "MLP block output, pooled over held-out tokens, worst layer"},
           "plain_svd_rank": r0, "lambda_frac": LAM_FRAC, "size_projection": sp,
           "reference_sizes_gib": {"ecqf_27b_actual": ref27, "ecqf_scaled_to_50b": ref50},
           "spectra": spectra, "rows": rows, "detail": {k: v["layers"] for k, v in res.items()}, "seconds": time.time() - t_start}
    C.save_json(C.HERE / "results_part01.json", out)
    print(json.dumps(sp))
    for r in rows:
        print(f"{r['id']:28s} bpw {r['bpw']:.3f}  block cos {r['block_cos_worst']:.4f} rel {r['block_rel_worst']:.4f}  "
              f"matrix cos {r['matrix_cos_worst']:.4f} rel {r['matrix_rel_worst']:.4f}  27B {r['proj_27b_gib']:.2f} GiB  "
              f"50B {r['proj_50b_gib']:.2f} GiB  {r['verdict']}")
    print(f"total {time.time() - t_start:.0f} s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
