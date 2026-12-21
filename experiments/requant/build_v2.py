#!/usr/bin/env python3
"""Build a requantized EctoQuant v2 `.ecqf` from the original BF16 checkpoint, streaming one shard at a time.

Same file format and kernels as v1 (3- and 4-bit rotated qlinears, groups of 128). Only modules whose (bits, method)
differ from the shipped recipe are requantized; every other tensor is copied byte for byte from the v1 file. The v1
file is opened read-only and never overwritten.

Calibration: the 96 x 384 sequences of `requant_gate.py calib` (64 WikiText-2 train, 32 Python stdlib; disjoint from
every evaluation set). Hessians come from dense BF16 propagation starting at the v1 int8 embedding, layer by layer.

  python3 -B experiments/requant/build_v2.py quantize --recipe attn_gptq      # resumable, downloads shards as needed
  python3 -B experiments/requant/build_v2.py write --recipe attn_gptq --out models/qwen3.8-27b-v2.ecqf

Disk: needs about 13 GiB for the output plus up to three 4 GiB shards at a time; shards not in --keep are deleted once
every layer they hold is done.
"""

from __future__ import annotations

import argparse
import copy
import gc
import hashlib
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.dont_write_bytecode = True
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT / "python"))
import requant_gate as G  # noqa: E402
import ecqformat as ef  # noqa: E402
import reference_runner as rr  # noqa: E402

REPO_ID = "Qwen/Qwen3.8-27B"
SHIPPED_MLP = (4, "gptq")
KEEP = {"model-00001-of-00018.safetensors", "model-00015-of-00018.safetensors", "model-00016-of-00018.safetensors",
        "model-00017-of-00018.safetensors", "model-00018-of-00018.safetensors"}
MIN_FREE_GIB = 20


def up128(n: int) -> int:
    return n + ef.pad128(n)


def shipped_spec(leaf: str, layer: int) -> tuple[int, str]:
    return SHIPPED_MLP if leaf in G.MLP_LEAVES else (G.upstream_attn_bits(leaf, layer), "rtn")


def free_gib() -> float:
    return shutil.disk_usage(ROOT).free / 2**30


def ensure_shards(index: dict, li: int) -> None:
    pre = f"model.language_model.layers.{li}."
    for shard in sorted({v for k, v in index.items() if k.startswith(pre)}):
        if (G.HF / shard).exists():
            continue
        if free_gib() < MIN_FREE_GIB:
            raise SystemExit(f"only {free_gib():.1f} GiB free; refusing to download {shard}")
        t0 = time.time()
        subprocess.run(["hf", "download", REPO_ID, shard, "--local-dir", str(G.HF)], check=True, capture_output=True)
        print(f"  downloaded {shard} in {time.time() - t0:.0f} s, {free_gib():.1f} GiB free", flush=True)


def drop_shards(index: dict, done_through: int) -> None:
    need = {}
    for k, v in index.items():
        if k.startswith("model.language_model.layers."):
            need[v] = max(need.get(v, -1), int(k.split("layers.")[1].split(".")[0]))
    for shard, last in need.items():
        if last <= done_through and shard not in KEEP and (G.HF / shard).exists():
            (G.HF / shard).unlink()
            print(f"  deleted {shard}", flush=True)


def cmd_quantize(a) -> int:
    import torch
    from hsos_v3.shared_dict import QuantMat

    mx = G.mx_()
    torch.set_num_threads(8)
    out_dir = G.WORK / f"v2_{a.recipe}"
    out_dir.mkdir(parents=True, exist_ok=True)
    prog_f = out_dir / "progress.json"
    prog = json.loads(prog_f.read_text()) if prog_f.exists() else {"next": 0}
    hf = G.HFLayers()
    w = rr.FileWeights(G.C.MODEL)
    tc = dict(w.tc)
    hid_f = out_dir / "hidden.npy"
    if prog["next"] == 0:
        seqs = json.loads((G.WORK / "calib_ids.json").read_text())
        hid = np.stack([np.array(w.embed(s).astype(mx.float32)) for s in seqs])
    else:
        hid = np.load(hid_f)
    t_all = time.time()
    for li in range(prog["next"], G.N_LAYERS):
        t0 = time.time()
        ensure_shards(hf.index, li)
        state = hf.layer_state(li)
        names = G.linear_names(state, li)
        todo = []
        for n in names:
            leaf = n.split(".")[-1]
            spec = G.recipe_spec(a.recipe, leaf, li)
            if spec != shipped_spec(leaf, li):
                todo.append((n, spec))
        rec = {n: (G.Recorder(state[n + ".weight"]) if any(n == t for t, _ in todo) else state[n + ".weight"]) for n in names}
        pm = G.one_layer(G.Provider(state, rec, tc), li)
        new = np.empty_like(hid)
        for k in range(hid.shape[0]):
            new[k] = np.array(pm.run_layers(mx.array(hid[k]), rr.Cache(pm)))
            if k % 8 == 7:
                mx.eval(*[r.H for r in rec.values() if isinstance(r, G.Recorder)])
        Hs = {n: np.array(r.H / r.n) for n, r in rec.items() if isinstance(r, G.Recorder)}
        t_h = time.time() - t0
        del pm, rec
        gc.collect()
        mx.clear_cache()
        layer = {}
        for n, (bits, method) in todo:
            d = w.manifest["modules"][n]
            qm = QuantMat.from_float(torch.from_numpy(state[n + ".weight"]), torch.from_numpy(Hs[n]) if method == "gptq" else None,
                                     bits, G.GS, method=method)
            if int(qm.seed) != d["rademacher_seed"] or int(qm.block) != d["block_size"]:
                raise RuntimeError(f"{n}: rotation (seed {qm.seed}, block {qm.block}) differs from the file "
                                   f"({d['rademacher_seed']}, {d['block_size']})")
            layer[f"{n}|qweight"] = qm.qweight.numpy()
            layer[f"{n}|scales"] = qm.scales.numpy().astype(np.float16)
            layer[f"{n}|zeros"] = qm.zeros.numpy().astype(np.float16)
            layer[f"{n}|bits"] = np.array(bits)
        np.savez(out_dir / f"layer_{li:02d}.npz", **layer)
        tmp = out_dir / "hidden.tmp.npy"
        np.save(tmp, new)
        tmp.replace(hid_f)
        hid = new
        prog["next"] = li + 1
        prog_f.write_text(json.dumps(prog))
        del state
        gc.collect()
        drop_shards(hf.index, li)
        print(f"layer {li}: {len(todo)}/{len(names)} linears requantized, Hessians {t_h:.0f} s, "
              f"quantized {time.time() - t0 - t_h:.0f} s, total {time.time() - t_all:.0f} s", flush=True)
    hid_f.unlink(missing_ok=True)
    return 0


def cmd_write(a) -> int:
    out_dir = G.WORK / f"v2_{a.recipe}"
    prog = json.loads((out_dir / "progress.json").read_text())
    if prog["next"] != G.N_LAYERS:
        raise SystemExit(f"quantize is not finished (next layer {prog['next']})")
    if a.out.resolve() == G.C.MODEL.resolve() or a.out.exists():
        raise SystemExit(f"refusing to overwrite {a.out}")
    src = ef.open_base(G.C.MODEL)
    m1 = src.manifest
    new_t: dict[str, np.ndarray] = {}
    changed = {}
    for li in range(G.N_LAYERS):
        z = np.load(out_dir / f"layer_{li:02d}.npz")
        for key in z.files:
            n, part = key.split("|")
            if part == "bits":
                changed[n] = int(z[key])
            else:
                new_t[m1["modules"][n][part]] = np.ascontiguousarray(z[key])
    m2 = copy.deepcopy(m1)
    for n, bits in changed.items():
        m2["modules"][n]["bits"] = bits
    dt = {np.dtype(np.uint32): "u32", np.dtype(np.int32): "u32", np.dtype(np.float16): "f16"}
    order = sorted(m1["tensors"], key=lambda k: m1["tensors"][k]["offset"])
    off = ef.HEADER_SIZE
    for k in order:
        t = m2["tensors"][k]
        if k in new_t:
            arr = new_t[k]
            if m1["tensors"][k]["dtype"] != dt[arr.dtype]:
                raise RuntimeError(f"{k}: dtype {arr.dtype} does not match stored {m1['tensors'][k]['dtype']}")
            t["shape"], t["nbytes"] = list(arr.shape), int(arr.nbytes)
        t["offset"] = off
        off = up128(off + t["nbytes"])
    data_end = off
    tmp = a.out.with_suffix(".partial")
    region = hashlib.sha256()
    with open(G.C.MODEL, "rb") as fin, open(tmp, "wb") as fout:
        fout.write(b"\0" * ef.HEADER_SIZE)
        pos = ef.HEADER_SIZE
        for k in order:
            t = m2["tensors"][k]
            gap = b"\0" * (t["offset"] - pos)
            if k in new_t:
                blob = new_t[k].tobytes()
            else:
                fin.seek(m1["tensors"][k]["offset"])
                blob = fin.read(t["nbytes"])
            fout.write(gap)
            fout.write(blob)
            if a.content_fingerprint:
                t["sha256"] = hashlib.sha256(blob).hexdigest()
            region.update(gap)
            region.update(blob)
            pos = t["offset"] + t["nbytes"]
        tail = b"\0" * (data_end - pos)
        fout.write(tail)
        region.update(tail)
        # the v1 fingerprint hashes only the tensor table (names, dtypes, shapes, offsets), so a requant with unchanged
        # shapes would keep the parent's fingerprint and accept its cartridges; per-tensor SHA-256 entries bind it to content
        fp = ef.tensor_table_sha256(m2["tensors"])
        e1 = m1["ecqf"]
        e2 = m2["ecqf"]
        e2["wrapped_by"] = "experiments/requant/build_v2.py"
        e2["created_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        e2["source"] = {"format": "ecqf-requant", "parent_base_fingerprint": e1["provenance"]["base_fingerprint"],
                        "parent_tensor_region_sha256": e1["source"].get("tensor_region_sha256"),
                        "tensor_region_sha256": region.hexdigest(), "recipe": a.recipe,
                        "calibration": "64 WikiText-2 train + 32 Python stdlib sequences of 384 tokens; dense BF16 propagation",
                        "requantized_modules": len(changed)}
        e2["provenance"]["base_fingerprint"] = fp.hex()
        e2["provenance"]["quantization"] = dict(e1["provenance"]["quantization"],
                                                requant_v2={"recipe": a.recipe, "modules": len(changed),
                                                            "bits": {str(b): sum(1 for v in changed.values() if v == b) for b in (3, 4)}})
        mb = json.dumps(m2, separators=(",", ":")).encode("utf-8")
        fout.write(mb)
        size = up128(data_end + len(mb))
        fout.write(b"\0" * (size - data_end - len(mb)))
        fout.seek(0)
        fout.write(ef.pack_ecqf_header(len(m2["tensors"]), data_end, len(mb), size, fp, hashlib.sha256(mb).digest(), flags=0))
    tmp.replace(a.out)
    print(json.dumps({"out": str(a.out.relative_to(ROOT)) if a.out.is_relative_to(ROOT) else a.out.name, "gib": size / 2**30,
                      "v1_gib": src.file_size / 2**30, "requantized_modules": len(changed), "base_fingerprint": fp.hex()}, indent=1))
    return 0


def cmd_selftest(a) -> int:
    """Writer layout check, no output file: with no module changed, the packed layout, fingerprint and tensor-region
    hash must equal the v1 file's exactly."""
    src = ef.open_base(G.C.MODEL)
    m1 = src.manifest
    order = sorted(m1["tensors"], key=lambda k: m1["tensors"][k]["offset"])
    off, bad = ef.HEADER_SIZE, 0
    region = hashlib.sha256()
    with open(G.C.MODEL, "rb") as fin:
        for k in order:
            t = m1["tensors"][k]
            bad += t["offset"] != off
            region.update(b"\0" * (t["offset"] - fin.tell()) if fin.tell() >= ef.HEADER_SIZE else b"")
            fin.seek(t["offset"])
            region.update(fin.read(t["nbytes"]))
            off = up128(off + t["nbytes"])
        region.update(b"\0" * (src.data_end - fin.tell()))
    res = {"offset_mismatches": int(bad), "data_end_match": off == src.data_end,
           "fingerprint_match": ef.tensor_table_sha256(m1["tensors"]) == src.fingerprint,
           "region_hash_match": region.hexdigest() == m1["ecqf"]["source"]["tensor_region_sha256"]}
    print(json.dumps(res))
    return 0 if all(v in (0, True) for v in res.values()) else 1


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=("quantize", "write", "selftest"))
    ap.add_argument("--recipe", choices=G.RECIPES[1:] + ("identity",), help="identity: write-path test with no module changed")
    ap.add_argument("--out", type=Path)
    ap.add_argument("--no-content-fingerprint", dest="content_fingerprint", action="store_false",
                    help="omit per-tensor sha256 entries (fingerprint then depends on layout only, as in v1)")
    a = ap.parse_args()
    return {"quantize": cmd_quantize, "write": cmd_write, "selftest": cmd_selftest}[a.cmd](a)


if __name__ == "__main__":
    raise SystemExit(main())
