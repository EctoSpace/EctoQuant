#!/usr/bin/env python3
"""Can the input embedding be stored at 4 bits instead of int8 without hurting the model?

The v2 file stores `model.embed_tokens` (248,320 x 5,120) as int8 with one f16 scale per row: 1.18 GiB, the largest
single tensor. A 4-bit copy (groups of 128, f16 scale and offset per group, the qlinear layout) would free about half
of that, to spend on higher-precision attention at the same file size. This script measures only the COST half of that
trade, from the original BF16 embedding (shard 3 of Qwen/Qwen3.8-27B):

  quant     error of each storage variant against BF16, per row (median, tail, worst rows, special tokens), and the
            real bytes each one needs. Also checks that our int8 encoder reproduces the stored v2 bytes.
  clone     APFS clone of the v2 file with only the embedding bytes replaced (copy-on-write, about 1.2 GB new disk).
            The native runner has no 4-bit embedding kernel yet, so the 4-bit rows are dequantized and re-encoded as
            int8 per row; the extra error of that re-encoding is reported by `quant`, and makes the measured cost a
            slight upper bound. The clone keeps v2's fingerprint (it is an experiment file, deleted after use).
  control   scores the first full-split WikiText windows with the unmodified v2 file and checks they equal the stored
            v2 full-split result exactly, so the variants can be paired against that stored result.
  wiki      native WikiText-2 perplexity of a clone (scope slice or full), paired per window against stored v2.
  code      native perplexity on the 24 Python code windows of Step 3 (stdlib files), for v2 and a clone.
  greedy    the 11 everyday prompts of experiments/mtp/spec_bench.py with --mtp on a clone: token agreement with the
            stored v2 plain runs (256 tokens) and draft acceptance against v2's.
  report    results/summary.json

Variants: q4g128 (asymmetric 4-bit RTN with clip search, group 128, no rotation; a lookup reads one row, so it needs
no rotation), q4g128rot (same after the qlinear rotation: Rademacher signs + block Hadamard, best of 4 seeds; a lookup
would have to rotate the row back), q4g64 (group 64).

Pass rule, fixed before any measurement: full-split WikiText ratio vs v2 <= 1.002 with the 95% upper bound <= 1.003,
and code ratio <= 1.003.

  python3 -B experiments/embed4/embed4_check.py quant
  python3 -B experiments/embed4/embed4_check.py clone --variant q4g128
  python3 -B experiments/embed4/embed4_check.py control
  python3 -B experiments/embed4/embed4_check.py wiki --variant q4g128 --scope slice
  python3 -B experiments/embed4/embed4_check.py code --variant q4g128
  python3 -B experiments/embed4/embed4_check.py greedy --variant q4g128
  python3 -B experiments/embed4/embed4_check.py report
"""

from __future__ import annotations

import argparse
import ctypes
import json
import math
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.dont_write_bytecode = True
sys.path.insert(0, str(ROOT / "python"))
sys.path.insert(0, str(ROOT / "HSOS3/src"))
sys.path.insert(0, str(ROOT / "benchmarks"))
sys.path.insert(0, str(ROOT / "experiments/mtp"))
import ecqformat as ef  # noqa: E402

WORK = HERE / "work"
RESULTS = HERE / "results"
V2 = ROOT / "models/qwen3.8-27b-v2.ecqf"
HEAD = ROOT / "models/qwen3.8-27b-v2.mtp.ecqf"
SHARD = ROOT / "models/hf_orig/model-00003-of-00018.safetensors"
EMB = "model.language_model.embed_tokens.weight"
TOKDIR = ROOT / "sidecars/qwen3.8-27b"
DYLIB = ROOT / "native/build/libectoquant.dylib"
V2_FULL = ROOT / "reports/fair_baselines/ppl/ectoquant_native_qwen3_8_27b_v2__full.json"
CODE_IDS = ROOT / "experiments/dsl_cartridge/work/ids.json"
BENCH_RUNS = ROOT / "experiments/mtp/work/spec_bench"
BENCH_GENERAL = ROOT / "experiments/mtp/results/spec_bench_general.json"
VARIANTS = {"q4g128": (128, False), "q4g128rot": (128, True), "q4g64": (64, False)}
CHUNK = 8192
SPECIAL_FROM = 248044  # <|im_end|>, <|endoftext|> and the other added tokens sit at the end of the vocabulary


def save(p: Path, obj) -> None:
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(obj, indent=1) + "\n", encoding="utf-8")


def load_bf16():
    import torch
    from safetensors import safe_open

    with safe_open(str(SHARD), framework="pt") as f:
        return f.get_tensor(EMB).to(torch.float32)


def stored_v2():
    b = ef.open_base(V2)
    T = b.manifest["tensors"]
    q, s = T["model.embed_tokens.weight_q"], T["model.embed_tokens.weight_scale"]
    mm = np.memmap(V2, dtype=np.uint8, mode="r")
    wq = mm[q["offset"]:q["offset"] + q["nbytes"]].view(np.int8).reshape(q["shape"])
    ws = mm[s["offset"]:s["offset"] + s["nbytes"]].view(np.float16).reshape(s["shape"])
    return wq, ws, q, s


def int8_rows(w):
    """Our int8 per-row encoder: scale = absmax / 127 (stored f16), q = round(w / scale)."""
    import torch

    sc = (w.abs().amax(dim=1, keepdim=True) / 127.0).clamp_min(1e-12).half()
    q = torch.round(w / sc.float()).clamp(-127, 127).to(torch.int8)
    return q, sc


def rot_params(w, block_max: int = 1024):
    from hsos_v2.butterfly_layer import apply_q_base
    from hsos_v3.shared_dict import choose_block_size

    block = choose_block_size(w.shape[1], max_block=block_max)
    best, best_mx = 0, float("inf")
    for sd in range(4):  # same rule as hsos_v3 best_seed (smallest abs max after rotation), over all rows in chunks
        mx = max(float(apply_q_base(w[r:r + CHUNK], block_size=block, seed=sd).abs().max()) for r in range(0, w.shape[0], CHUNK))
        if mx < best_mx:
            best, best_mx = sd, mx
    return block, best


def q4_dequant(wc, gs: int, rot: tuple[int, int] | None):
    """4-bit RTN (hsos_v3 rtn_quantize, clip search) of a row chunk; returns the dequantized rows in the original basis."""
    from hsos_v2.butterfly_layer import apply_q_base, apply_q_base_inverse
    from hsos_v3.shared_dict import rtn_quantize

    x = apply_q_base(wc, block_size=rot[0], seed=rot[1]) if rot else wc
    q, s, z = rtn_quantize(x, 4, gs)
    n, d = x.shape
    deq = (q.float().reshape(n, d // gs, gs) * s.float().unsqueeze(-1) + z.float().unsqueeze(-1)).reshape(n, d)
    return apply_q_base_inverse(deq, block_size=rot[0], seed=rot[1]) if rot else deq


def q4_bytes(V: int, d: int, gs: int) -> int:
    return V * d // 2 + 2 * V * (d // gs) * 2  # packed 4-bit codes + f16 scale and offset per group


def cmd_quant(a) -> int:
    import torch

    t0 = time.time()
    w = load_bf16()
    V, d = w.shape
    wq, ws, tq, ts = stored_v2()
    out = {"shape": [V, d], "source": f"{SHARD.name}:{EMB} (BF16)", "variants": {}}
    # int8 control: the encoder against the stored v2 bytes
    same_q = same_s = 0
    row_err = {k: np.empty(V, np.float64) for k in ["int8_stored", *VARIANTS, *[v + "_int8" for v in VARIANTS]]}
    rots = {k: (rot_params(w) if r else None) for k, (_, r) in VARIANTS.items()}
    print(f"rotation params {rots} ({time.time() - t0:.0f} s)", flush=True)
    enc = {k: (np.lib.format.open_memmap(WORK / f"{k}.q.npy", mode="w+", dtype=np.int8, shape=(V, d)),
               np.lib.format.open_memmap(WORK / f"{k}.s.npy", mode="w+", dtype=np.float16, shape=(V, 1))) for k in (a.variants or VARIANTS)}
    WORK.mkdir(parents=True, exist_ok=True)
    for r0 in range(0, V, CHUNK):
        r1 = min(r0 + CHUNK, V)
        wc = w[r0:r1]
        nrm = (wc ** 2).sum(1).clamp_min(1e-30)
        q8, s8 = int8_rows(wc)
        same_q += int((q8.numpy() == wq[r0:r1]).sum())
        same_s += int((s8.numpy() == ws[r0:r1]).sum())
        st = torch.from_numpy(wq[r0:r1].astype(np.float32)) * torch.from_numpy(ws[r0:r1].astype(np.float32))
        row_err["int8_stored"][r0:r1] = (((st - wc) ** 2).sum(1) / nrm).numpy()
        for k in enc:
            gs, _ = VARIANTS[k]
            dq = q4_dequant(wc, gs, rots[k])
            row_err[k][r0:r1] = (((dq - wc) ** 2).sum(1) / nrm).numpy()
            q, s = int8_rows(dq)
            enc[k][0][r0:r1] = q.numpy()
            enc[k][1][r0:r1] = s.numpy()
            back = q.float() * s.float()
            row_err[k + "_int8"][r0:r1] = (((back - wc) ** 2).sum(1) / nrm).numpy()
        if (r0 // CHUNK) % 5 == 0:
            print(f"  rows {r1}/{V}  {time.time() - t0:.0f} s", flush=True)
    for k in enc:
        enc[k][0].flush()
        enc[k][1].flush()
    tot = float((w ** 2).sum())

    def summ(e: np.ndarray) -> dict:
        nrm = (w ** 2).sum(1).numpy()
        worst = np.argsort(-e)[:10]
        return {"rel_mse": float((e * nrm).sum() / tot), "row_rel_err_median": float(np.median(e)),
                "row_rel_err_p99": float(np.quantile(e, 0.99)), "row_rel_err_p999": float(np.quantile(e, 0.999)),
                "row_rel_err_max": float(e.max()), "worst_rows": [[int(i), float(e[i])] for i in worst],
                "special_tokens_rel_err_max": float(e[SPECIAL_FROM:].max())}

    out["int8_control"] = {"weight_q_identical_fraction": same_q / (V * d), "weight_scale_identical_fraction": same_s / V,
                           "stored_int8": summ(row_err["int8_stored"]), "bytes": tq["nbytes"] + ts["nbytes"]}
    for k in enc:
        gs, r = VARIANTS[k]
        out["variants"][k] = {"group": gs, "rotated": r, "rotation": rots[k], "bytes": q4_bytes(V, d, gs),
                              "saves_gib": (tq["nbytes"] + ts["nbytes"] - q4_bytes(V, d, gs)) / 2**30,
                              "q4_vs_bf16": summ(row_err[k]), "q4_then_int8_vs_bf16 (what the clone stores)": summ(row_err[k + "_int8"])}
    out["seconds"] = time.time() - t0
    save(RESULTS / "quant.json", out)
    print(json.dumps({"int8_control": {k: v for k, v in out["int8_control"].items() if "fraction" in k},
                      **{k: {"saves_gib": v["saves_gib"], "rel_mse": v["q4_vs_bf16"]["rel_mse"],
                             "rel_mse_clone": v["q4_then_int8_vs_bf16 (what the clone stores)"]["rel_mse"]} for k, v in out["variants"].items()},
                      "stored_int8_rel_mse": out["int8_control"]["stored_int8"]["rel_mse"]}, indent=1))
    return 0


def clone_path(k: str) -> Path:
    return WORK / f"v2_embed4_{k}.ecqf"


def cmd_clone(a) -> int:
    dst = clone_path(a.variant)
    if dst.exists():
        dst.unlink()
    subprocess.run(["cp", "-c", str(V2), str(dst)], check=True)  # APFS clone: shares every block until written
    _, _, tq, ts = stored_v2()
    q = np.load(WORK / f"{a.variant}.q.npy", mmap_mode="r")
    s = np.load(WORK / f"{a.variant}.s.npy", mmap_mode="r")
    with open(dst, "r+b") as f:
        f.seek(tq["offset"])
        for r0 in range(0, q.shape[0], CHUNK):
            f.write(np.ascontiguousarray(q[r0:r0 + CHUNK]).tobytes())
        assert f.tell() == tq["offset"] + tq["nbytes"]
        f.seek(ts["offset"])
        f.write(np.ascontiguousarray(s).tobytes())
    print(f"wrote {dst.relative_to(ROOT)} (embedding bytes replaced; everything else shared with v2)")
    return 0


def harness():
    import wikitext_full_ppl as W

    W.OUT = RESULTS  # never write into reports/fair_baselines/ppl (public summary)
    return W


def cmd_control(a) -> int:
    W = harness()
    ids, _, _ = W.load_ids("full")
    ref = json.loads(V2_FULL.read_text())
    assert ref["ids_sha256"] == W.sha(ids), "stored v2 result scored different ids"
    lib = open_lib()
    h = lib.ecq_open(str(V2).encode(), None, str(TOKDIR).encode(), 0)
    tmp = WORK / "control_window.json"
    rows = []
    for (b, e), rw in list(zip(W.windows(len(ids)), ref["windows"]))[:a.windows]:
        if lib.ecq_score_ids(h, " ".join(map(str, ids[b:e])).encode(), str(tmp).encode()) < 0:
            raise RuntimeError(lib.ecq_last_error().decode())
        nll = -math.fsum(json.loads(tmp.read_text())["logprob_next"])
        rows.append({"begin": b, "nll_sum": nll, "stored": rw["nll_sum"], "identical": nll == rw["nll_sum"]})
        print(rows[-1], flush=True)
    res = {"windows": len(rows), "all_identical": all(r["identical"] for r in rows), "rows": rows}
    save(RESULTS / "control.json", res)
    print("control: current runner reproduces the stored v2 full-split windows exactly" if res["all_identical"] else "control FAILED")
    return 0 if res["all_identical"] else 1


def open_lib():
    lib = ctypes.CDLL(str(DYLIB))
    lib.ecq_open.restype = ctypes.c_long
    lib.ecq_open.argtypes = [ctypes.c_char_p, ctypes.c_char_p, ctypes.c_char_p, ctypes.c_long]
    lib.ecq_score_ids.restype = ctypes.c_long
    lib.ecq_score_ids.argtypes = [ctypes.c_long, ctypes.c_char_p, ctypes.c_char_p]
    lib.ecq_last_error.restype = ctypes.c_char_p
    return lib


def paired(base: list[dict], other: list[dict]) -> dict:
    W = harness()
    assert [w["begin"] for w in base] == [w["begin"] for w in other]
    p, lo, hi = W.paired_ratio_ci(base, other)
    return {"ratio": p, "ci95": [lo, hi]}


def cmd_wiki(a) -> int:
    W = harness()
    rec = W.run_native(a.scope, False, clone_path(a.variant))
    if a.scope == "full":
        ref = json.loads(V2_FULL.read_text())
        assert ref["ids_sha256"] == rec["ids_sha256"]
        rec["vs_v2"] = paired(ref["windows"], rec["windows"]) | {"v2_ppl": ref["ppl"]}
        save(RESULTS / f"{W.slug(rec['runner'])}__full.json", rec)
        print(json.dumps(rec["vs_v2"]))
    return 0


def cmd_code(a) -> int:
    wins = json.loads(CODE_IDS.read_text())["code"]
    lib = open_lib()
    out = {}
    for tag, path in (("v2", V2), (a.variant, clone_path(a.variant))):
        f = RESULTS / f"code_{tag}.json"
        if tag == "v2" and f.exists():
            out[tag] = json.loads(f.read_text())
            continue
        h = lib.ecq_open(str(path).encode(), None, str(TOKDIR).encode(), 0)
        if h < 0:
            raise RuntimeError(lib.ecq_last_error().decode())
        tmp = WORK / "code_window.json"
        rows = []
        for i, ids in enumerate(wins):
            if lib.ecq_score_ids(h, " ".join(map(str, ids)).encode(), str(tmp).encode()) < 0:
                raise RuntimeError(lib.ecq_last_error().decode())
            lp = json.loads(tmp.read_text())["logprob_next"]
            rows.append({"begin": i, "n_pred": len(lp), "nll_sum": -math.fsum(lp)})
        n = sum(r["n_pred"] for r in rows)
        out[tag] = {"file": path.name, "windows": rows, "n_pred": n, "ppl": math.exp(math.fsum(r["nll_sum"] for r in rows) / n)}
        save(f, out[tag])
        print(f"{tag}: code PPL {out[tag]['ppl']:.4f} over {n} predictions", flush=True)
    res = {"v2_ppl": out["v2"]["ppl"], "variant_ppl": out[a.variant]["ppl"], **paired(out["v2"]["windows"], out[a.variant]["windows"])}
    save(RESULTS / f"code_{a.variant}_vs_v2.json", res)
    print(json.dumps(res))
    return 0


def cmd_greedy(a) -> int:
    import spec_bench as SB

    bench = {r["name"]: r for r in json.loads(BENCH_GENERAL.read_text())["prompts"]}
    rows = []
    for p in SB.prompts_for("general", 0):
        ref = json.loads((BENCH_RUNS / f"{p['name']}_plain_0.json").read_text())
        out = WORK / f"greedy_{a.variant}_{p['name']}.json"
        r = SB.run(clone_path(a.variant), HEAD, None, p, 256, out)
        a_ids, b_ids = ref["output_ids"], r["output_ids"]
        first = next((i for i, (x, y) in enumerate(zip(a_ids, b_ids)) if x != y), None)
        rows.append({"name": p["name"], "identical": a_ids == b_ids, "first_divergence": first, "tokens": len(b_ids),
                     "acceptance": r["spec_acceptance"], "v2_acceptance": bench[p["name"]]["acceptance"]})
        print(rows[-1], flush=True)
    acc = sum(json.loads((WORK / f"greedy_{a.variant}_{r['name']}.json").read_text())["spec_accepted"] for r in rows)
    dr = sum(json.loads((WORK / f"greedy_{a.variant}_{r['name']}.json").read_text())["spec_drafts"] for r in rows)
    res = {"prompts": len(rows), "identical_to_v2": sum(r["identical"] for r in rows), "acceptance": acc / dr,
           "v2_acceptance": json.loads(BENCH_GENERAL.read_text())["summary"]["acceptance_overall"], "rows": rows}
    save(RESULTS / f"greedy_{a.variant}.json", res)
    print(json.dumps({k: v for k, v in res.items() if k != "rows"}))
    return 0


def cmd_tokens(a) -> int:
    """Where does the MMLU-Pro prompt-NLL difference come from? Per-position log-probs on 50 items, both files."""
    sys.path.insert(0, str(ROOT / "benchmarks"))
    import real_tasks as RT

    items = RT.items_mmlu_pro()[::20][:50]
    tok = RT.tokenizer()
    per = {}
    for tag, path in (("v2", V2), (a.variant, clone_path(a.variant))):
        run = RT.Runner(path, None, 4096)
        per[tag] = [run.score(tok.encode(RT.chat(it["prompt"]), add_special_tokens=False).ids)["logprob_next"] for it in items]
        RT_lib = run.lib
        RT_lib.ecq_close.argtypes = [ctypes.c_long]
        RT_lib.ecq_close(run.h)
    n_head = len(tok.encode("<|im_start|>user\n", add_special_tokens=False).ids)
    res = {"items": len(items), "template_head_tokens": n_head, "split": {}}
    for name, lo, hi in (("first 8 predictions", 0, 8), ("after the first 8", 8, None)):
        b = math.fsum(-x for r in per["v2"] for x in r[lo:hi])
        o = math.fsum(-x for r in per[a.variant] for x in r[lo:hi])
        n = sum(len(r[lo:hi]) for r in per["v2"])
        res["split"][name] = {"tokens": n, "v2_nll": b, "variant_nll": o, "ratio_per_token": math.exp((o - b) / n)}
    first = [[-r[i] for r in per[t]] for t in ("v2", a.variant) for i in range(4)]
    res["mean_nll_positions_0_to_3"] = {"v2": [sum(x) / len(x) for x in first[:4]], a.variant: [sum(x) / len(x) for x in first[4:]]}
    save(RESULTS / f"tokens_mmlu_pro_{a.variant}.json", res)
    print(json.dumps(res, indent=1))
    return 0


def cmd_rawtext(a) -> int:
    """Raw-text NLL (no chat template) of the Global-MMLU questions (all 750, five languages) and 300 MMLU-Pro
    questions, both files, paired. Replaces the prompt-NLL metric of real_tasks.py, which is measured inside a user
    turn where this chat model expects the turn to end, so its per-token values (7 to 15 nats) are mostly noise."""
    sys.path.insert(0, str(ROOT / "benchmarks"))
    import real_tasks as RT

    tok = RT.tokenizer()
    items = RT.items_global_mmlu() + RT.items_mmlu_pro()[::10][:300]
    head = "Answer the following multiple choice question with only the letter of the correct option.\n\n"
    texts = [(it["id"], it["group"] if it["id"].startswith("global") else "mmlu_pro", it["prompt"].split("\n\n", 1)[1]) for it in items]
    rows = {}
    for tag, path in (("v2", V2), (a.variant, clone_path(a.variant))):
        f = WORK / f"rawtext_{tag}.jsonl"
        done = {json.loads(x)["id"]: json.loads(x) for x in f.read_text().splitlines()} if f.exists() else {}
        run = RT.Runner(path, None, 4096)
        with open(f, "a", encoding="utf-8") as fh:
            for i, (iid, grp, text) in enumerate(texts):
                if iid in done:
                    continue
                ids = tok.encode(text, add_special_tokens=False).ids
                lp = run.score(ids)["logprob_next"]
                done[iid] = {"id": iid, "group": grp, "nll": -math.fsum(lp), "n": len(lp)}
                fh.write(json.dumps(done[iid]) + "\n")
                if i % 100 == 0:
                    print(tag, i, len(texts), flush=True)
        run.lib.ecq_close.argtypes = [ctypes.c_long]
        run.lib.ecq_close(run.h)
        rows[tag] = [done[iid] for iid, _, _ in texts]
    W = harness()
    res = {"instruction_line_removed": head.strip(), "groups": {}}
    for g in ["de", "es", "zh", "ja", "ar", "mmlu_pro", "all non-English"]:
        sel = [i for i, r in enumerate(rows["v2"]) if r["group"] == g or (g == "all non-English" and r["group"] in ("de", "es", "zh", "ja", "ar"))]
        B = [{"nll_sum": rows["v2"][i]["nll"], "n_pred": rows["v2"][i]["n"]} for i in sel]
        O = [{"nll_sum": rows[a.variant][i]["nll"], "n_pred": rows[a.variant][i]["n"]} for i in sel]
        p, lo, hi = W.paired_ratio_ci(B, O)
        res["groups"][g] = {"items": len(sel), "tokens": sum(b["n_pred"] for b in B),
                            "v2_nll_per_token": math.fsum(b["nll_sum"] for b in B) / sum(b["n_pred"] for b in B),
                            "ratio": p, "ci95": [lo, hi]}
    save(RESULTS / f"rawtext_{a.variant}.json", res)
    print(json.dumps(res, indent=1))
    return 0


def cmd_gsm8k_long(a) -> int:
    """GSM8K items that hit the 512-token limit on either file, re-run with 2,048 tokens on both (paired)."""
    sys.path.insert(0, str(ROOT / "benchmarks"))
    import real_tasks as RT

    base = json.loads((ROOT / "reports/real_tasks/qwen3.8-27b-v2/gsm8k.json").read_text())["rows"]
    var = json.loads((RESULTS / f"real_tasks/v2_embed4_{a.variant}/gsm8k.json").read_text())["rows"]
    ids = {r["id"] for r in base + var if r["truncated"]}
    items = [it for it in RT.items_gsm8k() if it["id"] in ids]
    tok = RT.tokenizer()
    out = {}
    for tag, path in (("v2", V2), (a.variant, clone_path(a.variant))):
        run = RT.Runner(path, HEAD, 4096)
        rows = []
        for it in items:
            r = RT.score_gsm8k(run, tok, it, max_new=2048)
            rows.append({k: r[k] for k in ("id", "gold", "answer", "correct", "new_tokens", "truncated")})
            print(tag, rows[-1], flush=True)
        run.lib.ecq_close.argtypes = [ctypes.c_long]
        run.lib.ecq_close(run.h)
        out[tag] = rows
    fix = {tag: {r["id"]: r for r in rows} for tag, rows in out.items()}
    merged = {tag: [fix[tag].get(r["id"], r) for r in rows] for tag, rows in (("v2", base), (a.variant, var))}
    res = {"rerun_items": len(items), "max_new_tokens": 2048,
           "accuracy_after_rerun": {t: sum(r["correct"] for r in m) / len(m) for t, m in merged.items()},
           "still_truncated": {t: sum(r["truncated"] for r in m) for t, m in merged.items()}, "rows": out}
    save(RESULTS / f"gsm8k_long_{a.variant}.json", res)
    print(json.dumps({k: v for k, v in res.items() if k != "rows"}))
    return 0


def cmd_report(a) -> int:
    res = {"pass_rule": "full-split WikiText ratio vs v2 <= 1.002 with 95% upper bound <= 1.003, and code ratio <= 1.003"}
    for f in sorted(RESULTS.glob("*.json")):
        if f.name != "summary.json":
            d = json.loads(f.read_text())
            res[f.stem] = {k: v for k, v in d.items() if k not in ("windows", "rows")}
    save(RESULTS / "summary.json", res)
    print(json.dumps(res, indent=1)[:4000])
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=("quant", "clone", "control", "wiki", "code", "greedy", "tokens", "rawtext", "gsm8k_long", "report"))
    ap.add_argument("--variant", choices=tuple(VARIANTS), default="q4g128")
    ap.add_argument("--variants", nargs="*", choices=tuple(VARIANTS), help="quant: variants to encode (default all)")
    ap.add_argument("--scope", choices=("slice", "full"), default="slice")
    ap.add_argument("--windows", type=int, default=10, help="control: full-split windows to re-score")
    a = ap.parse_args()
    WORK.mkdir(parents=True, exist_ok=True)
    return {"quant": cmd_quant, "clone": cmd_clone, "control": cmd_control, "wiki": cmd_wiki, "code": cmd_code,
            "greedy": cmd_greedy, "tokens": cmd_tokens, "rawtext": cmd_rawtext, "gsm8k_long": cmd_gsm8k_long, "report": cmd_report}[a.cmd](a)


if __name__ == "__main__":
    raise SystemExit(main())
