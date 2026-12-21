#!/usr/bin/env python3
"""Qwen3.5-9B: requantize the attention and DeltaNet linears with rotated GPTQ, keeping every bit width, every rotation
and every other tensor of the published file. A port of experiments/requant/build_v2.py (which made the Qwen3.8-27B
v2 file) to the 9B; the 27B scripts are not changed.

The published 9B (`models/qwen3.5-9b/qwen3.5-9b.ecqf`, fingerprint f566de22...) uses the HS-OS v3 v1 recipe: MLP
rotated GPTQ 4-bit, attention and DeltaNet linears rotated RTN at 3-bit (4-bit for v_proj, layer 0 and layers 30-31).
Here the 104 attention and DeltaNet linears are recomputed with GPTQ at the bits the file already stores, from the
original BF16 weights. The source file is opened read-only and never written.

Calibration: the 96 x 384 token sequences of the 27B v2 build (experiments/requant/work/calib_ids.json: 64 WikiText-2
train + 32 Python stdlib), which decode to the same text and re-encode to the same ids under the 9B tokenizer. Hessians
come from dense BF16 propagation, starting at the file's int8 embedding, layer by layer (as for the 27B).

Gates before any number is believed (each writes results/attn_gptq/<gate>.json):
  roundtrip   our RTN on the BF16 weights reproduces the stored attention tensors of layers 0, 1, 3, 30, 31 exactly
  refcheck    the MLX reference on the published file reproduces the native per-window NLL of the full-split run
  selftest    an identity write (no module changed) reproduces the source layout, fingerprint and tensor-region hash
Then:
  quantize    per layer: Hessians (MLX, GPU) and GPTQ (torch, CPU); resumable
  subset      paired per-window NLL on the first windows of the full split, MLX reference, three arms:
              shipped (stored RTN codes), gptq (new codes, same kernel), bf16attn (dense BF16 attention, upper bound)
  write       the new .ecqf (new file name; per-tensor SHA-256 for every tensor)

Run from the repository root, one line each (torch is not in the default environment):
  uv run --with 'torch>=2.11' python -B experiments/qwen35_9b/attn_gptq.py roundtrip
  uv run python -B experiments/qwen35_9b/attn_gptq.py refcheck
  uv run python -B experiments/qwen35_9b/attn_gptq.py selftest
  uv run --with 'torch>=2.11' python -B experiments/qwen35_9b/attn_gptq.py quantize
  uv run python -B experiments/qwen35_9b/attn_gptq.py subset --arm shipped|gptq|bf16attn
  SOURCE_DATE_EPOCH=1797681600 uv run python -B experiments/qwen35_9b/attn_gptq.py write --out models/qwen3.5-9b/qwen3.5-9b.ecqf

GPU commands refuse to start while another MLX or EctoQuant job is running (one model on the GPU at a time).
"""

from __future__ import annotations

import argparse
import copy
import gc
import hashlib
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.dont_write_bytecode = True
sys.path.insert(0, str(ROOT / "experiments/requant"))
sys.path.insert(0, str(ROOT / "python"))
import requant_gate as G  # noqa: E402  (Recorder, Provider, one_layer, linear_names; adds HSOS3/src and sct_probe)
import ecqformat as ef  # noqa: E402
import reference_runner as rr  # noqa: E402

# The parent: the first published 9B (f566de22...), kept aside after the replacement. The output of `write` is the
# current models/qwen3.5-9b/qwen3.5-9b.ecqf.
SRC = ROOT / "models/qwen3.5-9b-f566de22/qwen3.5-9b.ecqf"
SRC_FP = "f566de227a652c84"
HF_REVISION = "c202236235762e1c871ad0ccb60c8ee5ba337b9a"  # Qwen/Qwen3.5-9B revision the BF16 weights came from
HF = ROOT / "models/hf_orig_9b"
CALIB = ROOT / "experiments/requant/work/calib_ids.json"
IDS = ROOT / "reports/fair_baselines/ppl_work/full_ids.txt"
NATIVE_FULL = ROOT / "reports/qwen35_9b_eval/ppl/ectoquant_native_qwen3_5_9b__full.json"
WORK = HERE / "work/attn_gptq"
RESULTS = HERE / "results/attn_gptq"
GS = 128
ATTN = G.ATTN_LEAVES
BUSY = "train_cartridge|run_lang|probe_shape|mlx_lm|ectoquant (chat|serve|start)|wikitext_full_ppl|real_tasks"


def save(name: str, obj) -> None:
    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / name).write_text(json.dumps(obj, indent=1), encoding="utf-8")


def gpu_guard() -> None:
    r = subprocess.run(["pgrep", "-fl", BUSY], capture_output=True, text=True)
    mine = str(Path(__file__).name)
    others = [ln for ln in r.stdout.splitlines() if mine not in ln and "pgrep" not in ln]
    if others:
        raise SystemExit("another GPU job is running, not starting:\n" + "\n".join(others))


def up128(n: int) -> int:
    return n + ef.pad128(n)


def source():
    w = rr.FileWeights(SRC)
    if w.bm.fingerprint.hex()[:16] != SRC_FP:
        raise SystemExit(f"{SRC} is not the published 9B (fingerprint {w.bm.fingerprint.hex()[:16]})")
    return w


def attn_modules(w, li: int) -> list[str]:
    return sorted(n for n, d in w.manifest["modules"].items()
                  if d.get("type") == "qlinear" and n.startswith(f"model.layers.{li}.") and n.split(".")[-1] in ATTN)


class HFLayers:
    """Original BF16 weights of one decoder layer, keyed as the .ecqf names them (model.layers.N...)."""

    def __init__(self) -> None:
        self.index = json.loads((HF / "model.safetensors.index.json").read_text())["weight_map"]

    def layer_state(self, li: int) -> dict[str, np.ndarray]:
        from safetensors import safe_open

        pre = f"model.language_model.layers.{li}."
        keys = [k for k in self.index if k.startswith(pre)]
        out = {}
        for shard in sorted({self.index[k] for k in keys}):
            with safe_open(str(HF / shard), framework="pt") as f:
                for k in keys:
                    if self.index[k] == shard:
                        out["model.layers." + k[len("model.language_model.layers."):]] = f.get_tensor(k).float().numpy()
        return out


def stored(w, n: str) -> dict:
    d = w.manifest["modules"][n]
    return {"qweight": np.asarray(w.raw(d["qweight"])).view(np.int32), "scales": w.f32(d["scales"]), "zeros": w.f32(d["zeros"])}


# =============================================================================================
# gates
# =============================================================================================


def cmd_roundtrip(a) -> int:
    import torch
    from hsos_v3.shared_dict import QuantMat

    torch.set_num_threads(8)
    w = source()
    hf = HFLayers()
    rows = []
    for li in (0, 1, 3, 30, 31):
        state = hf.layer_state(li)
        for n in attn_modules(w, li):
            d = w.manifest["modules"][n]
            qm = QuantMat.from_float(torch.from_numpy(state[n + ".weight"]), None, d["bits"], GS, method="rtn")
            s = stored(w, n)
            rows.append({"module": n, "bits": d["bits"], "seed_match": int(qm.seed) == d["rademacher_seed"],
                         "block_match": int(qm.block) == d["block_size"],
                         "qweight_word_match": float(np.mean(qm.qweight.numpy().reshape(-1) == s["qweight"].reshape(-1))),
                         "scales_max_abs_diff": float(np.abs(qm.scales.float().numpy() - s["scales"].reshape(qm.scales.shape)).max()),
                         "zeros_max_abs_diff": float(np.abs(qm.zeros.float().numpy() - s["zeros"].reshape(qm.zeros.shape)).max())})
            print(rows[-1], flush=True)
    ok = all(r["seed_match"] and r["block_match"] and r["qweight_word_match"] == 1.0 and r["scales_max_abs_diff"] == 0.0
             and r["zeros_max_abs_diff"] == 0.0 for r in rows)
    save("roundtrip.json", {"pass": ok, "modules": rows})
    print(f"roundtrip: {'PASS' if ok else 'FAIL'} ({len(rows)} modules)")
    return 0 if ok else 1


def load_windows(k: int) -> list[tuple[int, list[int]]]:
    ids = [int(x) for x in IDS.read_text().split()]
    nat = json.loads(NATIVE_FULL.read_text())
    if hashlib.sha256(" ".join(map(str, ids)).encode()).hexdigest() != nat["ids_sha256"] or len(ids) != nat["ids"]:
        raise SystemExit("full_ids.txt is not the id list of the published 9B run")
    return [(wd["begin"], ids[wd["begin"]:wd["begin"] + wd["n_pred"] + 1]) for wd in nat["windows"][:k]]


def window_nll(pm, w, s: list[int]):
    mx = G.mx_()
    h = pm.run_layers(w.embed(s), rr.Cache(pm))
    lg = pm.lm_head(rr.rms1p(h[:-1], pm.norm, w.tc["rms_norm_eps"]))
    tgt = mx.array(s[1:])
    nll = mx.sum(mx.logsumexp(lg.astype(mx.float32), axis=-1) - mx.take_along_axis(lg.astype(mx.float32), tgt[:, None], axis=-1)[:, 0])
    return float(nll)


def cmd_refcheck(a) -> int:
    from partial import PartialModel

    gpu_guard()
    w = source()
    pm = PartialModel(w, range(w.tc["num_hidden_layers"]), head=True)
    nat = json.loads(NATIVE_FULL.read_text())["windows"]
    rows = []
    for k, (b, s) in enumerate(load_windows(a.windows)):
        got = window_nll(pm, w, s)
        ref = nat[k]["nll_sum"]
        rows.append({"begin": b, "mlx_nll": got, "native_nll": ref, "rel_diff": abs(got - ref) / ref})
        print(rows[-1], flush=True)
    worst = max(r["rel_diff"] for r in rows)
    ok = worst < 1e-4
    save("refcheck.json", {"pass": ok, "gate_rel_diff": 1e-4, "worst_rel_diff": worst, "windows": rows})
    print(f"refcheck: {'PASS' if ok else 'FAIL'} (worst relative NLL difference {worst:.2e})")
    return 0 if ok else 1


# =============================================================================================
# quantize
# =============================================================================================


def cmd_quantize(a) -> int:
    import torch
    from hsos_v3.shared_dict import QuantMat

    gpu_guard()
    mx = G.mx_()
    torch.set_num_threads(8)
    w = source()
    tc = dict(w.tc)
    nl = tc["num_hidden_layers"]
    hf = HFLayers()
    WORK.mkdir(parents=True, exist_ok=True)
    prog_f = WORK / "progress.json"
    prog = json.loads(prog_f.read_text()) if prog_f.exists() else {"next": 0}
    calib_sha = hashlib.sha256(CALIB.read_bytes()).hexdigest()
    prog.setdefault("calib_sha256", calib_sha)
    if prog["calib_sha256"] != calib_sha:
        raise SystemExit("calibration ids changed since the run started")
    hid_f = WORK / "hidden.npy"
    if prog["next"] == 0:
        seqs = json.loads(CALIB.read_text())
        hid = np.stack([np.array(w.embed(s).astype(mx.float32)) for s in seqs])
    else:
        hid = np.load(hid_f)
    t_all = time.time()
    for li in range(prog["next"], nl):
        t0 = time.time()
        state = hf.layer_state(li)
        names = G.linear_names(state, li)
        todo = attn_modules(w, li)
        if not set(todo) <= set(names):
            raise RuntimeError(f"layer {li}: modules {sorted(set(todo) - set(names))} missing from the BF16 weights")
        rec = {n: (G.Recorder(state[n + ".weight"]) if n in todo else state[n + ".weight"]) for n in names}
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
        layer, err = {}, {}
        for n in todo:
            d = w.manifest["modules"][n]
            W = torch.from_numpy(state[n + ".weight"])
            H = torch.from_numpy(Hs[n])
            qm = QuantMat.from_float(W, H, d["bits"], GS, method="gptq")
            if int(qm.seed) != d["rademacher_seed"] or int(qm.block) != d["block_size"]:
                raise RuntimeError(f"{n}: rotation (seed {qm.seed}, block {qm.block}) differs from the file "
                                   f"({d['rademacher_seed']}, {d['block_size']})")
            layer[f"{n}|qweight"] = qm.qweight.numpy()
            layer[f"{n}|scales"] = qm.scales.numpy().astype(np.float16)
            layer[f"{n}|zeros"] = qm.zeros.numpy().astype(np.float16)
            layer[f"{n}|bits"] = np.array(d["bits"])
            err[n] = {"bits": d["bits"], "proxy_gptq": proxy_err(W, H, qm), "proxy_rtn": proxy_err(W, H, QuantMat.from_float(W, None, d["bits"], GS, method="rtn"))}
        np.savez(WORK / f"layer_{li:02d}.npz", **layer)
        (WORK / f"layer_{li:02d}.err.json").write_text(json.dumps(err, indent=1))
        tmp = WORK / "hidden.tmp.npy"
        np.save(tmp, new)
        tmp.replace(hid_f)
        hid = new
        prog["next"] = li + 1
        prog_f.write_text(json.dumps(prog))
        del state
        gc.collect()
        r = [v["proxy_gptq"] / v["proxy_rtn"] for v in err.values()]
        print(f"layer {li}: {len(todo)} linears, Hessians {t_h:.0f} s, GPTQ {time.time() - t0 - t_h:.0f} s, "
              f"output-error proxy GPTQ/RTN median {np.median(r):.3f}, total {time.time() - t_all:.0f} s", flush=True)
    hid_f.unlink(missing_ok=True)
    return 0


def proxy_err(W, H, qm) -> float:
    """tr(E H E^T) / tr(W H W^T) with E = W - dequant(qm): relative output error on the calibration inputs."""
    import torch
    from hsos_v2.butterfly_layer import apply_q_base_inverse
    from hsos_v3.shared_dict import unpack_u32

    bits, block, seed = int(qm.bits), int(qm.block), int(qm.seed)
    s, z = qm.scales.float(), qm.zeros.float()
    out_f, ng = s.shape
    q = unpack_u32(qm.qweight, bits, ng * GS).float().reshape(out_f, ng, GS)
    deq = apply_q_base_inverse((q * s.unsqueeze(-1) + z.unsqueeze(-1)).reshape(out_f, ng * GS), block_size=block, seed=seed)
    E = W.float() - deq
    Hf = H.float()
    return float(torch.sum((E @ Hf) * E) / torch.sum((W.float() @ Hf) * W.float()))


# =============================================================================================
# subset eval (MLX reference, paired per window)
# =============================================================================================


class Mixed:
    """FileWeights with the attention and DeltaNet linears swapped: 'gptq' = new codes through the same QLinear kernel,
    'bf16attn' = dense original weights."""

    def __init__(self, w, arm: str) -> None:
        self.w, self.arm, self.tc, self.manifest = w, arm, w.tc, w.manifest
        self.hf = HFLayers() if arm == "bf16attn" else None
        self.npz: dict[int, dict] = {}
        self.state: dict[int, dict] = {}

    def dense(self, name):
        return self.w.dense(name)

    def embed(self, ids):
        return self.w.embed(ids)

    def linear(self, name: str):
        leaf = name.split(".")[-1]
        if self.arm == "shipped" or leaf not in ATTN or not name.startswith("model.layers."):
            return self.w.linear(name)
        mx = G.mx_()
        li = int(name.split(".")[2])
        if self.arm == "bf16attn":
            if li not in self.state:
                self.state = {li: self.hf.layer_state(li)}
            m = mx.array(self.state[li][name + ".weight"])
            return lambda x: x @ m.T
        if li not in self.npz:
            self.npz = {li: dict(np.load(WORK / f"layer_{li:02d}.npz"))}
        z = self.npz[li]
        d = self.manifest["modules"][name]
        return rr.QLinear(d, mx.array(z[f"{name}|qweight"].view(np.uint32)), mx.array(z[f"{name}|scales"].astype(np.float32)),
                          mx.array(z[f"{name}|zeros"].astype(np.float32)), mx.array(self.w.signs(d["in"], d["rademacher_seed"])), None, None)


def cmd_subset(a) -> int:
    from partial import PartialModel

    gpu_guard()
    w = source()
    pm = PartialModel(Mixed(w, a.arm), range(w.tc["num_hidden_layers"]), head=True)
    rows, t0 = [], time.time()
    for b, s in load_windows(a.windows):
        rows.append({"begin": b, "n_pred": len(s) - 1, "nll_sum": window_nll(pm, w, s)})
    n = sum(r["n_pred"] for r in rows)
    ppl = math.exp(math.fsum(r["nll_sum"] for r in rows) / n)
    save(f"subset_{a.arm}.json", {"arm": a.arm, "windows": rows, "n_pred": n, "ppl": ppl, "seconds": time.time() - t0})
    print(f"subset {a.arm}: PPL {ppl:.4f} over {n} predictions ({len(rows)} windows) in {time.time() - t0:.0f} s")
    return 0


# =============================================================================================
# write
# =============================================================================================


def write(out: Path, changed_from_npz: bool) -> dict:
    src = ef.open_base(SRC)
    m1 = src.manifest
    new_t: dict[str, np.ndarray] = {}
    changed = {}
    nl = m1["text_config"]["num_hidden_layers"]
    if changed_from_npz:
        prog = json.loads((WORK / "progress.json").read_text())
        if prog["next"] != nl:
            raise SystemExit(f"quantize is not finished (next layer {prog['next']})")
        for li in range(nl):
            z = np.load(WORK / f"layer_{li:02d}.npz")
            for key in z.files:
                n, part = key.split("|")
                if part == "bits":
                    changed[n] = int(z[key])
                else:
                    new_t[m1["modules"][n][part]] = np.ascontiguousarray(z[key])
    m2 = copy.deepcopy(m1)
    for n, bits in changed.items():
        if m1["modules"][n]["bits"] != bits:
            raise RuntimeError(f"{n}: bits {bits} differ from the file ({m1['modules'][n]['bits']})")
    dt = {np.dtype(np.uint32): "u32", np.dtype(np.int32): "u32", np.dtype(np.float16): "f16"}
    order = sorted(m1["tensors"], key=lambda k: m1["tensors"][k]["offset"])
    off = ef.HEADER_SIZE
    for k in order:
        t = m2["tensors"][k]
        if k in new_t:
            arr = new_t[k]
            if m1["tensors"][k]["dtype"] != dt[arr.dtype] or list(arr.shape) != m1["tensors"][k]["shape"]:
                raise RuntimeError(f"{k}: {arr.dtype} {arr.shape} does not match stored {m1['tensors'][k]['dtype']} {m1['tensors'][k]['shape']}")
        t["offset"] = off
        off = up128(off + t["nbytes"])
    data_end = off
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".partial")
    region = hashlib.sha256()
    with open(SRC, "rb") as fin, open(tmp, "wb") as fout:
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
            t["sha256"] = hashlib.sha256(blob).hexdigest()
            region.update(gap)
            region.update(blob)
            pos = t["offset"] + t["nbytes"]
        tail = b"\0" * (data_end - pos)
        fout.write(tail)
        region.update(tail)
        fp = ef.tensor_table_sha256(m2["tensors"])
        if changed:
            e1, e2 = m1["ecqf"], m2["ecqf"]
            e2["wrapped_by"] = "experiments/qwen35_9b/attn_gptq.py"
            sde = os.environ.get("SOURCE_DATE_EPOCH", "").strip()
            e2["created_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(int(sde) if sde else None))
            e2["source"] = {"format": "ecqf-requant", "parent_base_fingerprint": e1["provenance"]["base_fingerprint"],
                            "parent_tensor_region_sha256": e1["source"].get("tensor_region_sha256"),
                            "tensor_region_sha256": region.hexdigest(), "recipe": "attn_gptq",
                            "calibration": "64 WikiText-2 train + 32 Python stdlib sequences of 384 tokens (the 27B v2 set); dense BF16 propagation",
                            "requantized_modules": len(changed), "attention_from": {"model_id": "Qwen/Qwen3.5-9B", "hf_revision": HF_REVISION}}
            e2["provenance"]["base_fingerprint"] = fp.hex()
            e2["provenance"]["quantization"] = dict(e1["provenance"]["quantization"],
                                                    attention="v2 rotated GPTQ, gs 128, 4-bit v_proj / layer 0 / layers >= 30, else 3-bit (requantized by experiments/qwen35_9b/attn_gptq.py)")
        mb = json.dumps(m2, separators=(",", ":")).encode("utf-8")
        fout.write(mb)
        size = up128(data_end + len(mb))
        fout.write(b"\0" * (size - data_end - len(mb)))
        fout.seek(0)
        fout.write(ef.pack_ecqf_header(len(m2["tensors"]), data_end, len(mb), size, fp, hashlib.sha256(mb).digest(), flags=0))
    tmp.replace(out)
    return {"out": str(out.relative_to(ROOT)) if out.is_relative_to(ROOT) else out.name, "bytes": size, "src_bytes": src.file_size,
            "requantized_modules": len(changed), "base_fingerprint": fp.hex(), "tensor_region_sha256": region.hexdigest(),
            "src_fingerprint": src.fingerprint.hex(), "src_tensor_region_sha256": m1["ecqf"]["source"]["tensor_region_sha256"],
            "data_end": data_end, "src_data_end": src.data_end}


def cmd_selftest(a) -> int:
    out = WORK / "identity_test.ecqf"
    r = write(out, changed_from_npz=False)
    with open(SRC, "rb") as f1, open(out, "rb") as f2:
        h1, h2 = hashlib.sha256(), hashlib.sha256()
        f1.seek(ef.HEADER_SIZE)
        f2.seek(ef.HEADER_SIZE)
        left = r["src_data_end"] - ef.HEADER_SIZE
        while left > 0:
            n = min(left, 1 << 26)
            h1.update(f1.read(n))
            h2.update(f2.read(n))
            left -= n
    res = {"fingerprint_match": r["base_fingerprint"] == r["src_fingerprint"], "region_hash_match": r["tensor_region_sha256"] == r["src_tensor_region_sha256"],
           "data_end_match": r["data_end"] == r["src_data_end"], "data_bytes_match": h1.hexdigest() == h2.hexdigest(), **r}
    out.unlink()
    ok = all(res[k] for k in ("fingerprint_match", "region_hash_match", "data_end_match", "data_bytes_match"))
    save("selftest.json", {"pass": ok, **res})
    print(json.dumps({k: res[k] for k in ("fingerprint_match", "region_hash_match", "data_end_match", "data_bytes_match")}), "PASS" if ok else "FAIL")
    return 0 if ok else 1


def cmd_write(a) -> int:
    if a.out.resolve() == SRC.resolve() or a.out.exists():
        raise SystemExit(f"refusing to overwrite {a.out}")
    r = write(a.out, changed_from_npz=True)
    save("write.json", r)
    print(json.dumps(r, indent=1))
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=("roundtrip", "refcheck", "selftest", "quantize", "subset", "write"))
    ap.add_argument("--arm", choices=("shipped", "gptq", "bf16attn"))
    ap.add_argument("--windows", type=int, default=48)
    ap.add_argument("--out", type=Path)
    a = ap.parse_args()
    if a.cmd == "refcheck" and a.windows == 48:
        a.windows = 4
    return {"roundtrip": cmd_roundtrip, "refcheck": cmd_refcheck, "selftest": cmd_selftest, "quantize": cmd_quantize,
            "subset": cmd_subset, "write": cmd_write}[a.cmd](a)


if __name__ == "__main__":
    raise SystemExit(main())
