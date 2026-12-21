#!/usr/bin/env python3
"""Part 2 checks that need no generation: cartridge integrity and binding, frozen-base proof, and the norm drift of
every plated weight in float64.

Norm drift: for each module the cartridge touches, W_off = Wq H S and W_on = Wq B(theta) H S with theta exactly as
the native loader builds it (float32 base 0 + int8 * scale). Reported: relative Frobenius-norm change, worst relative
row-norm change, and the relative weight change ||W_on - W_off|| / ||W_off|| (which is not zero: the rotation moves
the weights, it just cannot change their norms).

  python3 -B experiments/sct_probe/verify_cartridge.py [--ecpl models/sct_skill_test.ecpl]
"""

from __future__ import annotations

import argparse
import hashlib
import subprocess
import sys
from pathlib import Path

import numpy as np

import common as C
import reference_runner as rr


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(16 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ecpl", type=Path, default=C.CARTRIDGE)
    ap.add_argument("--tag", default="")
    a = ap.parse_args()
    blob = a.ecpl.read_bytes()
    e = C.ef.read_ecpl(blob)
    w = rr.FileWeights(C.MODEL)
    insp = subprocess.run([sys.executable, "-B", "python/inspect_ecqf.py", C.rel(a.ecpl), "--base", C.rel(C.MODEL)],
                          cwd=C.ROOT, capture_output=True, text=True)
    verify_line = [ln for ln in insp.stdout.splitlines() if ln.startswith("verify")]
    before = (C.WORK / "ecqf_sha_before.txt").read_text().split()[0]
    after = sha256(C.MODEL)
    rows = []
    for p in e["plates"]:
        d = w.manifest["modules"][p.name]
        signs = w.signs(d["in"], d["rademacher_seed"])
        base = w.f32(d["phase_theta"]).astype(np.float32)
        theta = (base + np.frombuffer(p.q, dtype=np.int8).astype(np.float32).reshape(len(p.strides), p.half_dim)
                 * np.float32(p.scale)).astype(np.float64)
        Wq = C.dequant_stored(w, p.name).astype(np.float64)
        off = C.stored_to_eff(Wq, signs, d["block_size"])
        on = C.stored_to_eff(Wq, signs, d["block_size"], theta, d["phase_strides"])
        fo, fn = np.linalg.norm(off), np.linalg.norm(on)
        ro, rn = np.linalg.norm(off, axis=1), np.linalg.norm(on, axis=1)
        rows.append({"module": p.name, "frob_rel_drift": abs(fn - fo) / fo, "row_rel_drift_max": float(np.max(np.abs(rn - ro) / ro)),
                     "weight_rel_change": float(np.linalg.norm(on - off) / fo), "max_abs_theta": float(np.abs(theta).max())})
        print(f"{p.name:34s} frob drift {rows[-1]['frob_rel_drift']:.2e}  row drift max {rows[-1]['row_rel_drift_max']:.2e}  "
              f"weight change {rows[-1]['weight_rel_change']:.4f}", flush=True)
    rec = {"ecpl": C.rel(a.ecpl), "file_bytes": len(blob), "file_kib": len(blob) / 1024, "plates": len(e["plates"]),
           "angles": sum(len(p.q) for p in e["plates"]), "rs_bad_blocks": e["rs_bad_blocks"],
           "fingerprint_matches_base": e["fingerprint"] == w.bm.fingerprint, "inspect": verify_line[0] if verify_line else insp.stdout[-400:],
           "inspect_exit": insp.returncode, "ecqf_sha256_before": before, "ecqf_sha256_after": after, "ecqf_unchanged": before == after,
           "frob_rel_drift_max": max(r["frob_rel_drift"] for r in rows), "row_rel_drift_max": max(r["row_rel_drift_max"] for r in rows),
           "weight_rel_change_mean": float(np.mean([r["weight_rel_change"] for r in rows])), "meta": e["meta"], "modules": rows}
    C.save_json(C.HERE / f"results_verify{'_' + a.tag if a.tag else ''}.json", rec)
    print({k: rec[k] for k in ("file_bytes", "plates", "fingerprint_matches_base", "inspect", "ecqf_unchanged",
                                "frob_rel_drift_max", "row_rel_drift_max", "weight_rel_change_mean")})
    return 0 if rec["ecqf_unchanged"] and rec["fingerprint_matches_base"] and insp.returncode == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
