#!/usr/bin/env python3
"""Collect every number the EctoQuant web page shows from the repo's result files.

Writes site/EctoQuant/data.js (window.EQ = {...}). The page renders its tables and charts from that object only, so
re-running this after new results land updates the page and nothing on it is typed by hand. A result that does not
exist yet is written as null and the page shows it as "pending".
"""
from __future__ import annotations

import json
import re
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "site/EctoQuant/data.js"


def load(rel: str):
    p = ROOT / rel
    return json.loads(p.read_text()) if p.exists() else None


def ecqf_gib() -> float:
    """Model file size (v1 and v2 are the same size; v1 now lives on the backup disk). On a checkout without
    models/ keep the value the previous data.js recorded."""
    for n in ("qwen3.8-27b", "qwen3.8-27b-v2"):
        m = ROOT / f"models/{n}.ecqf"
        if m.exists():
            return m.stat().st_size / 2**30
    prev = json.loads(OUT.read_text(encoding="utf-8").split("=", 1)[1].rstrip().rstrip(";"))
    return next(r["gib"] for r in prev["baselines"]["rows"] if "ectoquant" in r["key"])


ECQF_GIB = ecqf_gib()


def baselines() -> dict:
    ppl = load("reports/fair_baselines/ppl/summary.json")["scopes"]["full"]
    res = load("reports/fair_baselines/results.json")
    speed = {}
    for r in res["rows"]:
        k = r["runner"]
        if k == "ectoquant_native_fast_prefill":
            continue
        e = speed.setdefault(k, {"tok": [], "mem": [], "ttft": [], "gib": r["weights_gib"], "paired": None})
        e["tok"].append(r["decode_tok_per_s"])
        e["mem"].append(r["unified_memory_gib"])
        e["ttft"].append(r["first_token_seconds"])
        if r.get("paired_native_speedup"):
            e["paired"] = r["paired_native_speedup"]["median"]
    names = {"ectoquant_native": "EctoQuant v1", "ectoquant_native [qwen3.8-27b-v2]": "EctoQuant v2",
             "gguf:Qwen3.8-27B-UD-IQ4_XS.gguf": "llama.cpp IQ4_XS", "gguf:Qwen3.8-27B-UD-Q4_K_XL.gguf": "llama.cpp Q4_K_XL",
             "mlx:Qwen3.8-27B-4bit-mlx": "MLX 4-bit"}
    rows = []
    for k, label in names.items():
        p = ppl.get(k, {})
        s = speed.get(k if "v2" not in k else "ectoquant_native")
        rows.append({"key": k, "label": label, "ppl": p.get("ppl"), "ppl_ratio_v1": p.get("ratio_vs_native"),
                     "ppl_ci": p.get("ratio_ci95"),
                     "gib": ECQF_GIB if "ectoquant" in k else (s or {}).get("gib"),
                     "decode_min": min(s["tok"]) if s and "v2" not in k else None,
                     "decode_max": max(s["tok"]) if s and "v2" not in k else None,
                     "memory_gib": statistics.median(s["mem"]) if s and "v2" not in k else None,
                     "ttft_s": statistics.median(s["ttft"]) if s and "v2" not in k else None,
                     "paired_speed_vs_native": s["paired"] if s and "ectoquant" not in k else None,
                     "predictions": p.get("n_pred")})
    return {"rows": rows, "on_pareto_front": res.get("ectoquant_on_pareto_front")}


def v2_extra() -> dict:
    sp = load("experiments/requant/results/speed_v1_v2.json")
    tc = load("experiments/requant/results/tamper_check.json")
    ins = load("experiments/requant/results/v2_inspect.json")
    gen = load("experiments/requant/results/v2_generate.json")
    ref = ROOT / "experiments/requant/results/v2_refuses_v1_cartridge.txt"
    return {"speed": None if not sp else {"v1": sp["median_decode_tok_per_s"]["v1"], "v2": sp["median_decode_tok_per_s"]["v2"],
                                          "ratio": sp["paired_ratio_v2_over_v1"]["median"], "rounds": sp["paired_ratio_v2_over_v1"]["rounds"]},
            "tamper_caught": None if not tc else tc["caught_by_per_tensor_hash"],
            "inspect_checks": None if not ins else ins.get("checks_passed", ins.get("passed")),
            "content_hashes": None if not ins else (ins.get("deep") or {}).get("tensors_with_content_hash"),
            "sample": None if not gen else gen.get("text"),
            "refuses_v1_cartridge": None if not ref.exists() else "base fingerprint does not match" in ref.read_text()}


def gate() -> list:
    lab = {"shipped": "Shipped recipe", "repro": "Shipped recipe, re-run", "attn_gptq": "Calibrated attention (GPTQ)",
           "gu3": "3-bit gate/up MLP", "attn4_gu3": "4-bit attention, 3-bit gate/up", "mlp3": "All MLP 3-bit",
           "bf16": "No quantization (bound)"}
    out = []
    for r in load("experiments/requant/results/summary.json"):
        out.append({"recipe": r["recipe"], "label": lab.get(r["recipe"], r["recipe"]), "gib": r["gib_54_63"],
                    "wiki": r["wiki_ratio"][0] - 1, "wiki_ci": [r["wiki_ratio"][1] - 1, r["wiki_ratio"][2] - 1],
                    "code": r["code_ratio"][0] - 1})
    return out


def heal() -> list:
    rows = []
    for tag, label in (("mlp3", "All MLP 3-bit, not healed"), ("mlp3+heal_lr1e-3", "Healed, lr 1e-3"), ("mlp3+heal", "Healed, lr 1e-4")):
        d = load(f"experiments/requant/results/{tag}.json")
        if d:
            rows.append({"label": label, "wiki_ppl": d.get("wiki_ppl"), "code_ppl": d.get("code_ppl")})
    return rows


def step3() -> dict:
    R = ROOT / "experiments/dsl_cartridge/results"
    base = load("experiments/dsl_cartridge/results/base.json")
    bw, bc = base["wiki_subset"]["ppl"], base["code"]["ppl"]
    runs = []
    for p in sorted(R.glob("*_lr*_kl*_s*.json")):
        if p.name.startswith("native_"):
            continue
        d = json.loads(p.read_text())
        m, sk = d["meta"], d["skill"]
        runs.append({"tag": d["tag"], "arm": m["arm"], "lr": m["lr"], "kl": m["kl"], "seed": m["seed"], "params": m["params"], "ecpl_bytes": m.get("ecpl_bytes"),
                     "test": sk["test"]["exact"], "test_n": sk["test"]["n"], "ood": sk["ood"]["exact"], "ood_n": sk["ood"]["n"],
                     "wiki": d["wiki_subset"]["ppl"] / bw - 1, "code": d["code"]["ppl"] / bc - 1})
    native = {}
    for p in sorted(R.glob("native_*.json")):
        d = json.loads(p.read_text())
        native[d["tag"]] = {"mode": d["mode"], "splits": {s: {k: v for k, v in r.items() if k != "rows"} for s, r in d["splits"].items()}}
    return {"base_test": base["skill"]["test"]["exact"], "runs": runs, "native": native or None}


def misc() -> dict:
    sg = load("experiments/mtp/results/spec_bench_general.json")
    sc = load("experiments/mtp/results/spec_bench_cartridge.json")
    hb = load("experiments/mtp/results/mtp_head_build.json")
    le = load("experiments/lossless/results/code_entropy.json")
    vi = load("experiments/vision/results/ask.json")
    tr = load("trainer/results/toyl_smoke.report.json")
    def spec(s: dict) -> dict:
        m = s["summary"]
        return {"prompts": m["prompts"], "identical": m["all_token_identical"] and m["all_top10_bitwise_identical"],
                "acceptance": m["acceptance_overall"], "plain": m["median_plain_tok_s"], "mtp": m["median_mtp_tok_s"],
                "speedup": m["paired_speedup_median"], "speedup_min": m["paired_speedup_min"], "speedup_max": m["paired_speedup_max"],
                "ttft_plain": m["median_first_token_s"]["plain"], "ttft_mtp": m["median_first_token_s"]["mtp"]}

    return {"mtp": {"general": spec(sg), "cartridge": spec(sc), "head_mib": hb["mib"], "params": hb["params"]},
            "lossless": {"stored_bpw": le["mean_stored_bits_per_weight"], "entropy_bpw": le["mean_h0_bits_per_weight"],
                         "file_gib": le["file_gib"], "floor_gib": le["file_gib_if_entropy_coded_h0"]},
            "vision": [{"image": r["image"], "answer": r["answer"], "pass": r["pass"], "no_image": r["no_image_answer"]} for r in vi["rows"]],
            "trainer": None if not tr else {k: tr.get(k) for k in ("held_out_token_acc_before", "held_out_token_acc_after",
                                                                   "train_seconds", "total_seconds")}}


def real_tasks():
    """MMLU-Pro, Global-MMLU, GSM8K and HumanEval on the v2 file. The prompt-NLL field is left out on purpose: the
    likelihood of text inside a chat user turn is not a quality measure (see benchmarks/real_tasks.py)."""
    names = {"mmlu_pro": "MMLU-Pro", "global_mmlu": "Global-MMLU", "gsm8k": "GSM8K", "humaneval": "HumanEval"}
    what = {"mmlu_pro": "hard multiple choice, 14 subjects, up to 10 options", "global_mmlu": "multiple choice in German, Spanish, Chinese, Japanese and Arabic",
            "gsm8k": "school maths word problems, written answer", "humaneval": "Python functions, run against hidden tests"}
    out = []
    for k, label in names.items():
        d = load(f"reports/real_tasks/qwen3.8-27b-v2/{k}.json")
        if not d:
            continue
        s = d["summary"]
        out.append({"key": k, "label": label, "what": what[k], "items": s["items"], "accuracy": s["accuracy"], "ci": s["accuracy_ci95"],
                    "by_group": s.get("accuracy_by_group"), "truncated": s.get("truncated"), "tok_s": s.get("median_decode_tok_per_s"),
                    "acceptance": s.get("draft_acceptance"), "median_new_tokens": s.get("median_new_tokens")})
    return out or None


def longctx():
    ex = load("reports/real_tasks/qwen3.8-27b-v2/longctx.json")
    fa = load("reports/real_tasks/qwen3.8-27b-v2-fast-prefill/longctx.json")
    ll = load("reports/real_tasks/llama_cpp/prefill_q4_k_xl.json")
    if not ex:
        return None
    def rows(d):
        return None if not d else [{"n": int(n), "tok_s": r["median_prefill_tok_per_s"], "first_token_s": r["median_first_token_seconds"],
                                    "retrieved": r["retrieved"], "of": r["of"]} for n, r in sorted(d["summary"]["by_length"].items(), key=lambda x: int(x[0]))]
    return {"exact": rows(ex), "fast": rows(fa),
            "llama": None if not ll else [{"n": r["n_prompt"], "tok_s": r["avg_ts"], "samples": len(r["samples_ts"])} for r in ll],
            "llama_file": None if not ll else ll[0]["model_filename"], "retrieved": ex["summary"]["accuracy"], "items": ex["summary"]["items"]}


def embed4():
    q = load("experiments/embed4/results/quant.json")
    w = load("experiments/embed4/results/ectoquant_native_v2_embed4_q4g64__full.json")
    c64 = load("experiments/embed4/results/code_q4g64_vs_v2.json")
    c128 = load("experiments/embed4/results/code_q4g128_vs_v2.json")
    cmp_ = load("experiments/embed4/results/real_tasks/v2_embed4_q4g64/compare_vs_base.json")
    raw = load("experiments/embed4/results/rawtext_q4g64.json")
    if not (q and w and c64):
        return None
    lab = {"mmlu_pro": "MMLU-Pro", "global_mmlu": "Global-MMLU", "gsm8k": "GSM8K", "humaneval": "HumanEval"}
    tasks = [] if not cmp_ else [{"label": lab[k], "base": s["accuracy_base"], "other": s["accuracy_other"], "diff_ci": s["accuracy_diff_ci95"],
                                  "gained": s["gained"], "lost": s["lost"]} for k, s in ((k, cmp_["suites"][k]) for k in lab if k in cmp_["suites"])]
    rw = None if not raw else raw["groups"].get("all non-English")
    return {"saves_gib": q["variants"]["q4g64"]["saves_gib"], "saves_gib_g128": q["variants"]["q4g128"]["saves_gib"],
            "wiki_ratio": w["vs_v2"]["ratio"], "wiki_ci": w["vs_v2"]["ci95"], "code_ratio": c64["ratio"], "code_ci": c64["ci95"],
            "code_ratio_g128": None if not c128 else c128["ratio"], "code_ci_g128": None if not c128 else c128["ci95"],
            "tasks": tasks, "rawtext_ratio": None if not rw else rw["ratio"], "rawtext_ci": None if not rw else rw["ci95"],
            "rawtext_tokens": None if not rw else rw["tokens"]}


def qwen4():
    """Qwen4-35B-A3B (mixture of experts, vision, MTP) converted to EctoQuant: experiments/qwen4/results/."""
    R = "experiments/qwen4/results/"
    ours, com, ab = load(R + "ecqf_ecq_ppl32.json"), load(R + "mlxcommunity_ppl32.json"), load(R + "mlxcommunity_ablation.json")
    bench, cbench, ref = load(R + "ecqf_ecq_bench.json"), load(R + "mlxcommunity_bench.json"), load(R + "mlx4_g64.json")
    vis, vchk, mtp, lay = load(R + "vision_ask.json"), load(R + "vision_check.json"), load(R + "mtp_bench.json"), load(R + "check_layers.json")
    if not (ours and ref):
        return None
    f = ROOT / "models/qwen4-35b-a3b.ecqf"
    side = ROOT / "models/qwen4-35b-a3b.sidecars"
    prev = (json.loads(OUT.read_text(encoding="utf-8").split("=", 1)[1].rstrip().rstrip(";")).get("qwen4") or {}) if OUT.exists() else {}
    def gib(p, prev_gib=None):
        """File size in GiB; on a checkout without models/ the value the previous data.js recorded."""
        return p.stat().st_size / 2**30 if p.exists() else prev_gib
    def speed(b):
        return None if not b else [{"n": int(k), "prefill": v["prefill_tok_s"], "decode": v["decode_tok_s"], "ttft": v["ttft_s"]}
                                   for k, v in b.items() if k.isdigit()]
    return {"ref_ppl": ref["ref_ppl"], "windows": ours["windows"], "seq": ours["seq"],
            "ours": {"gib": gib(f, (prev.get("ours") or {}).get("gib")), "ppl": ours["ppl"], "kl": ours["kl_per_token"], "top1": ours["top1_agree"]},
            "community": None if not com else {"gib": float(re.search(r"\(([\d.]+) GiB", ab["model"]).group(1)) if ab else None, "ppl": com["ppl"], "kl": com["kl_per_token"], "top1": com["top1_agree"]},
            "ablation": None if not ab else ab["rows"],
            "speed": speed(bench), "peak_gib": (bench or {}).get("peak_mem_GiB"),
            "community_speed": speed(cbench), "community_peak_gib": (cbench or {}).get("peak_mem_GiB"),
            "vision_mib": gib(side / "vision.ecqf") * 1024 if (side / "vision.ecqf").exists() else prev.get("vision_mib"),
            "mtp_mib": gib(side / "mtp.ecqf") * 1024 if (side / "mtp.ecqf").exists() else prev.get("mtp_mib"),
            "vision_check": vchk, "vision": None if not vis else [{k: r[k] for k in ("image", "question", "answer", "pass", "decode_tok_s", "prefill_s")} for r in vis["rows"]],
            "mtp": None if not mtp else {k: mtp[k] for k in ("plain", "k1", "k2", "k3") if k in mtp},
            "layers_checked": None if not lay else len(lay), "layer_max_rel_err": None if not lay else max(r["update_rel_err"] for r in lay)}


def main() -> int:
    data = {"baselines": baselines(), "v2": v2_extra(), "gate": gate(), "heal": heal(), "step3": step3(), **misc(),
            "tasks": real_tasks(), "longctx": longctx(), "embed4": embed4(), "qwen4": qwen4()}
    OUT.write_text("window.EQ = " + json.dumps(data, indent=1) + ";\n", encoding="utf-8")
    print(f"wrote {OUT.relative_to(ROOT)} ({OUT.stat().st_size:,} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
