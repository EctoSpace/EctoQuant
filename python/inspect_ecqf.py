#!/usr/bin/env python3
"""Inspect and verify an EctoQuant `.ecqf`, an HS-OS v3 `.hsos3` (+ manifest.json), or an `.ecpl` cartridge.

Zero torch, zero numpy: struct, json, hashlib, zlib only. Exit status 0 only if every check passes.

  python3 python/inspect_ecqf.py PATH [--manifest M] [--deep] [--base BASE] [--json OUT]
"""

from __future__ import annotations

import argparse
import collections
import json
import math
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ecqformat as ef  # noqa: E402

SIDECARS = ("config.json", "tokenizer.json", "tokenizer_config.json", "chat_template.jinja",
            "generation_config.json", "vocab.json", "merges.txt")


class Checks:
    def __init__(self) -> None:
        self.passed = 0
        self.failures: list[str] = []

    def ok(self, cond: bool, msg: str) -> bool:
        if cond:
            self.passed += 1
        else:
            self.failures.append(msg)
        return cond


def human(n: float) -> str:
    for unit in ("B", "KiB", "MiB", "GiB", "TiB"):
        if abs(n) < 1024 or unit == "TiB":
            return f"{n:,.2f} {unit}" if unit != "B" else f"{int(n):,} B"
        n /= 1024
    return str(n)


def check_header(bm: ef.BaseModel, c: Checks) -> None:
    h = bm.header
    tensors = bm.manifest["tensors"]
    c.ok(h["alignment"] == ef.ALIGN, f"alignment {h['alignment']} != 128")
    c.ok(h["data_offset"] == ef.HEADER_SIZE, f"data offset {h['data_offset']} != 128")
    c.ok(h["file_size"] == bm.file_size, f"header file size {h['file_size']} != actual {bm.file_size}")
    c.ok(h["tensor_count"] == len(tensors), f"header tensor count {h['tensor_count']} != manifest {len(tensors)}")
    c.ok(ef.tensor_table_sha256(tensors) == bm.fingerprint, "canonical tensor table SHA-256 != header")
    if bm.kind == "hsos3":
        c.ok(h["version"] == 1, f"hsos3 version {h['version']} != 1")
    else:
        import hashlib
        c.ok(h["version_major"] == 1, f"ecqf major version {h['version_major']} != 1")
        c.ok(h["data_end"] % ef.ALIGN == 0, "data_end not 128-aligned")
        c.ok(h["manifest_offset"] == h["data_end"], "manifest offset != data_end")
        c.ok(h["manifest_offset"] + h["manifest_nbytes"] <= bm.file_size, "manifest trailer beyond EOF")
        c.ok(hashlib.sha256(bm.manifest_bytes).hexdigest() == h["manifest_sha256"], "manifest trailer SHA-256 mismatch")
        c.ok(bm.file_size % ef.ALIGN == 0, "ecqf file size not a multiple of 128")


def check_tensors(bm: ef.BaseModel, c: Checks) -> dict:
    tensors = bm.manifest["tensors"]
    order = sorted(tensors.items(), key=lambda kv: kv[1]["offset"])
    gaps_total = 0
    with open(bm.path, "rb") as f:
        prev_end = bm.data_offset
        for name, t in order:
            off, nb, dt, shape = t["offset"], t["nbytes"], t["dtype"], t["shape"]
            c.ok(dt in ef.ITEMSIZE, f"{name}: unknown dtype {dt}")
            c.ok(off % ef.ALIGN == 0, f"{name}: offset {off} not 128-aligned")
            c.ok(nb == math.prod(shape) * ef.ITEMSIZE.get(dt, 0), f"{name}: nbytes {nb} != prod{shape} * itemsize({dt})")
            c.ok(off + nb <= bm.data_end, f"{name}: ends at {off + nb} past data end {bm.data_end}")
            gap = off - prev_end
            if c.ok(0 <= gap < ef.ALIGN, f"{name}: gap {gap} before tensor (overlap or hole)") and gap:
                f.seek(prev_end)
                c.ok(f.read(gap) == b"\x00" * gap, f"{name}: nonzero padding before tensor")
            gaps_total += max(gap, 0)
            prev_end = off + nb
        tail = bm.data_end - prev_end
        if c.ok(0 <= tail < ef.ALIGN, f"tail padding {tail} after last tensor out of range"):
            f.seek(prev_end)
            c.ok(f.read(tail) == b"\x00" * tail, "nonzero tail padding")
        gaps_total += max(tail, 0)
    return {"padding_bytes": gaps_total, "first_offset": order[0][1]["offset"], "last_end": prev_end}


def check_modules(m: dict, c: Checks) -> dict:
    T = m["tensors"]
    referenced: set[str] = set()
    stats = collections.Counter()
    by_bits = collections.defaultdict(lambda: collections.Counter())

    def ref(mod: str, key: str, name: str | None, dtype: str | None, shape: list[int] | None) -> None:
        if not c.ok(name in T, f"{mod}.{key}: tensor {name!r} missing"):
            return
        referenced.add(name)
        if dtype:
            c.ok(T[name]["dtype"] == dtype, f"{mod}.{key}: dtype {T[name]['dtype']} != {dtype}")
        if shape is not None:
            c.ok(T[name]["shape"] == shape, f"{mod}.{key}: shape {T[name]['shape']} != {shape}")

    for mod, d in m["modules"].items():
        ty = d.get("type")
        if ty == "dense":
            ref(mod, "tensor", d["tensor"], None, None)
            if d["tensor"] in T:
                stats["dense_params"] += math.prod(T[d["tensor"]]["shape"])
                stats["dense_bytes"] += T[d["tensor"]]["nbytes"]
        elif ty == "int8_embedding":
            V, D = d["num_embeddings"], d["embedding_dim"]
            ref(mod, "weight_q", d["weight_q"], "i8", [V, D])
            ref(mod, "weight_scale", d["weight_scale"], "f16", [V, 1])
            stats["embed_params"] += V * D
            stats["embed_bytes"] += V * D + V * 2
        elif ty == "qlinear":
            o, i, b, gs, B = d["out"], d["in"], d["bits"], d["group_size"], d["block_size"]
            c.ok(b in (3, 4), f"{mod}: bits {b} not in (3, 4)")
            c.ok(i % gs == 0 and i % B == 0, f"{mod}: in {i} not divisible by group {gs} / block {B}")
            c.ok(B > 0 and (B & (B - 1)) == 0, f"{mod}: block_size {B} not a power of two")
            words = i // 8 if b == 4 else 3 * i // 32
            ref(mod, "qweight", d["qweight"], "u32", [o, words])
            ref(mod, "scales", d["scales"], "f16", [o, i // gs])
            ref(mod, "zeros", d["zeros"], "f16", [o, i // gs])
            rname = f"rademacher.{i}.{d['rademacher_seed']}"
            ref(mod, "rademacher", rname, "u8", [(i + 7) // 8])
            qb = o * words * 4 + 2 * o * (i // gs) * 2
            by_bits[b]["params"] += o * i
            by_bits[b]["bytes"] += qb
            by_bits[b]["modules"] += 1
            if d.get("phase_theta"):
                S = len(d["phase_strides"])
                ref(mod, "phase_theta", d["phase_theta"], "f32", [S, i // 2])
                for s in d["phase_strides"]:
                    c.ok(s > 0 and i % (2 * s) == 0, f"{mod}: phase stride {s} does not tile in={i}")
                stats["phase_angles"] += S * (i // 2)
                stats["phase_plates"] += 1
                stats["phase_bytes"] += S * (i // 2) * 4
        else:
            c.ok(False, f"{mod}: unknown module type {ty!r}")
    for r in m.get("rademacher", []):
        ref("rademacher", f"{r['dim']}.{r['seed']}", r["tensor"], "u8", [(r["dim"] + 7) // 8])
        stats["rademacher_bytes"] += T.get(r["tensor"], {}).get("nbytes", 0)
    orphans = sorted(set(T) - referenced)
    c.ok(not orphans, f"{len(orphans)} tensors not referenced by any module: {orphans[:5]}")
    return {"stats": stats, "by_bits": {k: dict(v) for k, v in sorted(by_bits.items())}}


def check_theta_zero(bm: ef.BaseModel, c: Checks) -> int:
    """Count nonzero f32 phase angles (the shipped checkpoint must be the exact identity)."""
    nz = 0
    T = bm.manifest["tensors"]
    with open(bm.path, "rb") as f:
        for _mod, d in ef.plated_modules(bm.manifest):
            t = T[d["phase_theta"]]
            f.seek(t["offset"])
            blob = f.read(t["nbytes"])
            if blob.count(0) != len(blob):
                import struct
                nz += sum(1 for v in struct.unpack(f"<{len(blob) // 4}f", blob) if v != 0.0)
    return nz


def inspect_base(path: Path, manifest: Path | None, deep: bool) -> tuple[dict, Checks]:
    c = Checks()
    t0 = time.perf_counter()
    bm = ef.open_base(path, manifest)
    check_header(bm, c)
    tinfo = check_tensors(bm, c)
    minfo = check_modules(bm.manifest, c)
    nz_theta = check_theta_zero(bm, c)
    m = bm.manifest
    T = m["tensors"]
    n_rad = sum(1 for k in T if k.startswith("rademacher."))
    stats = minfo["stats"]
    qparams = sum(v["params"] for v in minfo["by_bits"].values())
    total_params = qparams + stats["embed_params"] + stats["dense_params"]
    prov: dict = {"model_id": m.get("model_id"), "hf_architecture": m.get("hf_architecture"),
                  "base_fingerprint": bm.fingerprint.hex()}
    ecqf = m.get("ecqf")
    if ecqf:
        prov.update(ecqf.get("provenance", {}))
        prov["source"] = ecqf.get("source")
    else:
        prov["hf_revision"] = None
        prov["hf_revision_note"] = "not recorded by the HS-OS v3 converter"
        prov["sidecar_sha256"] = {n: ef.sha256_file(path.parent / n) for n in SIDECARS if (path.parent / n).exists()}
    deep_info = None
    if deep:
        with open(path, "rb") as f:
            region = ef.sha256_range(f, bm.data_offset, bm.data_end)
            hashed = [(n, t) for n, t in T.items() if "sha256" in t]  # spec 3.2: content-bound fingerprint (v1.1)
            for n, t in hashed:
                c.ok(ef.sha256_range(f, t["offset"], t["offset"] + t["nbytes"]) == t["sha256"], f"{n}: tensor SHA-256 mismatch")
        deep_info = {"tensor_region_sha256": region, "tensors_with_content_hash": len(hashed)}
        c.ok(not hashed or len(hashed) == len(T), f"only {len(hashed)} of {len(T)} tensors carry a content hash")
        src = (ecqf or {}).get("source", {}).get("tensor_region_sha256")
        if src:
            c.ok(src == region, "tensor region SHA-256 differs from the hash recorded at wrap time")
    report = {
        "file": str(path), "kind": bm.kind, "file_bytes": bm.file_size, "header": bm.header,
        "tensors_total": len(T), "tensors_model": len(T) - n_rad, "tensors_rademacher": n_rad,
        "modules": dict(collections.Counter(d.get("type") for d in m["modules"].values())),
        "dtypes": dict(collections.Counter(t["dtype"] for t in T.values())),
        "params": {"total_weight_params": total_params, "qlinear": qparams, "qlinear_by_bits": minfo["by_bits"],
                   "int8_embedding": stats["embed_params"], "dense_bf16": stats["dense_params"],
                   "phase_angles_f32": stats["phase_angles"], "phase_plates": stats["phase_plates"],
                   "nonzero_phase_angles": nz_theta},
        "bytes": {"qlinear": sum(v["bytes"] for v in minfo["by_bits"].values()), "embedding": stats["embed_bytes"],
                  "dense": stats["dense_bytes"], "phase_plates": stats["phase_bytes"],
                  "rademacher": stats["rademacher_bytes"], "alignment_padding": tinfo["padding_bytes"]},
        "provenance": prov, "deep": deep_info, "seconds": round(time.perf_counter() - t0, 2),
    }
    return report, c


def print_base(r: dict, c: Checks) -> None:
    p, b = r["params"], r["bytes"]
    print(f"file          {r['file']}  ({r['kind']}, {r['file_bytes']:,} bytes = {human(r['file_bytes'])})")
    print(f"header        version {r['header']['version']}, align {r['header']['alignment']}, "
          f"tensor count {r['header']['tensor_count']:,}")
    print(f"tensors       {r['tensors_total']:,} total = {r['tensors_model']:,} model tensors + "
          f"{r['tensors_rademacher']} Rademacher sign masks")
    print(f"modules       {r['modules']}")
    print(f"dtypes        {r['dtypes']}")
    print(f"params        {p['total_weight_params']:,} weight params ({p['total_weight_params'] / 1e9:.3f} B) "
          "= qlinear out*in + int8 embedding V*d + dense bf16 elements")
    for bits, v in p["qlinear_by_bits"].items():
        print(f"  {bits}-bit qlinear  {v['modules']:4d} modules  {v['params']:>15,} params  {human(v['bytes']):>12}  "
              f"{v['bytes'] * 8 / v['params']:.3f} bits/weight incl. f16 scales+zeros")
    print(f"  int8 embed            {p['int8_embedding']:>15,} params  {human(b['embedding']):>12}  "
          f"{b['embedding'] * 8 / max(p['int8_embedding'], 1):.3f} bits/weight incl. f16 row scale")
    print(f"  dense bf16            {p['dense_bf16']:>15,} params  {human(b['dense']):>12}")
    print(f"  phase plates (f32)    {p['phase_angles_f32']:>15,} angles  {human(b['phase_plates']):>12}  "
          f"{p['phase_plates']} plates, nonzero angles: {p['nonzero_phase_angles']}")
    allw = sum(v["bytes"] for v in p["qlinear_by_bits"].values()) + b["embedding"] + b["dense"]
    print(f"  overall               {allw * 8 / p['total_weight_params']:.3f} bits/weight (weights + quant metadata)")
    print(f"  rademacher masks {human(b['rademacher'])}, alignment padding {human(b['alignment_padding'])}")
    pv = r["provenance"]
    print(f"provenance    model_id {pv.get('model_id')}  ({pv.get('hf_architecture')})")
    print(f"              base fingerprint (tensor table SHA-256) {pv['base_fingerprint']}")
    print(f"              HF revision: {pv.get('hf_revision') or 'NOT RECORDED'}"
          f"{'  (' + pv['hf_revision_note'] + ')' if pv.get('hf_revision_note') else ''}")
    for n, h in (pv.get("sidecar_sha256") or {}).items():
        print(f"              sidecar {n:24s} sha256 {h}")
    if pv.get("source"):
        print(f"              wrapped from {pv['source'].get('format')} header sha256 {pv['source'].get('header_sha256')}")
    if r["deep"]:
        print(f"deep          tensor region SHA-256 {r['deep']['tensor_region_sha256']}")
        if r["deep"].get("tensors_with_content_hash"):
            print(f"deep          per-tensor content hashes verified: {r['deep']['tensors_with_content_hash']}")


def inspect_ecpl(path: Path, base: Path | None) -> tuple[dict, Checks]:
    c = Checks()
    blob = path.read_bytes()
    try:
        e = ef.read_ecpl(blob)
    except ValueError as exc:
        c.ok(False, str(exc))
        return {"file": str(path), "error": str(exc)}, c
    c.ok(True, "integrity")
    if e["rs_bad_blocks"] is not None:
        c.ok(e["rs_bad_blocks"] == 0, f"{e['rs_bad_blocks']} RS blocks have nonzero syndromes")
    nz = sum(sum(1 for v in p.q if v) for p in e["plates"])
    angles = sum(len(p.q) for p in e["plates"])
    if base:
        bm = ef.open_base(base)
        c.ok(bm.fingerprint == e["fingerprint"], "cartridge base fingerprint != base model fingerprint")
        mods = dict(ef.plated_modules(bm.manifest))
        for p in e["plates"]:
            d = mods.get(p.name)
            if c.ok(d is not None, f"plate {p.name}: no such plated qlinear in base"):
                c.ok(p.strides == d["phase_strides"], f"plate {p.name}: strides {p.strides} != {d['phase_strides']}")
                c.ok(p.half_dim == d["in"] // 2, f"plate {p.name}: half_dim {p.half_dim} != {d['in'] // 2}")
    rep = {"file": str(path), "kind": "ecpl", "file_bytes": e["file_nbytes"], "version": e["version"],
           "plates": len(e["plates"]), "angles": angles, "nonzero_angles": nz, "stored_nbytes": e["stored_nbytes"],
           "raw_nbytes": e["raw_nbytes"], "rs_nsym": e["rs_nsym"], "rs_parity_nbytes": e["rs_parity_nbytes"],
           "rs_bad_blocks": e["rs_bad_blocks"], "fingerprint": e["fingerprint"].hex(), "meta": e["meta"]}
    return rep, c


def print_ecpl(r: dict) -> None:
    if "error" in r:
        return
    print(f"file          {r['file']}  (ecpl v{r['version']}, {r['file_bytes']:,} bytes = {human(r['file_bytes'])})")
    print(f"plates        {r['plates']} plates, {r['angles']:,} angles, {r['nonzero_angles']:,} nonzero")
    print(f"payload       raw {r['raw_nbytes']:,} B -> zlib {r['stored_nbytes']:,} B, "
          f"RS(255,{255 - r['rs_nsym']}) parity {r['rs_parity_nbytes']:,} B, bad blocks {r['rs_bad_blocks']}")
    print(f"binds to      base fingerprint {r['fingerprint']}")
    print(f"meta          {json.dumps(r['meta'])}")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("path", type=Path)
    ap.add_argument("--manifest", type=Path, help="manifest.json for a raw .hsos3 (default: sibling file)")
    ap.add_argument("--deep", action="store_true", help="also SHA-256 the whole tensor region (reads every byte)")
    ap.add_argument("--base", type=Path, help="for .ecpl: base .ecqf/.hsos3 to check the binding against")
    ap.add_argument("--json", type=Path, help="write the full report as JSON")
    a = ap.parse_args()
    with open(a.path, "rb") as f:
        magic = f.read(4)
    if magic == ef.ECPL_MAGIC:
        rep, c = inspect_ecpl(a.path, a.base)
        print_ecpl(rep)
    else:
        rep, c = inspect_base(a.path, a.manifest, a.deep)
        print_base(rep, c)
    rep["checks_passed"] = c.passed
    rep["failures"] = c.failures
    if a.json:
        a.json.parent.mkdir(parents=True, exist_ok=True)
        a.json.write_text(json.dumps(rep, indent=1, default=str), encoding="utf-8")
    status = "PASS" if not c.failures else "FAIL"
    print(f"verify        {status}: {c.passed:,} checks passed, {len(c.failures)} failed"
          + (f" ({rep.get('seconds')} s)" if "seconds" in rep else ""))
    for msg in c.failures[:25]:
        print(f"  FAIL {msg}")
    if len(c.failures) > 25:
        print(f"  ... {len(c.failures) - 25} more")
    return 0 if not c.failures else 1


if __name__ == "__main__":
    sys.exit(main())
