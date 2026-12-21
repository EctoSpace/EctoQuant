#!/usr/bin/env python3
"""Build an EctoQuant `.ecqf` of Qwen/Qwen3.5-9B on one CUDA GPU with the HS-OS v3 recipe that made Qwen3.8-27B v1.

Qwen3.5-9B has the same text architecture as Qwen3.8-27B (`qwen3_5_text`: three Gated DeltaNet layers then one gated
full-attention layer, partial RoPE 0.25, untied lm_head, 248,320-token vocabulary); only the sizes differ (32 layers,
hidden 4096, intermediate 12288, 16 query heads, 32 DeltaNet value heads). So the HS-OS v3 converter runs unchanged;
this driver only points it at the 9B and at its own output folder, then measures and wraps the result.

Recipe (HS-OS v3, as for the 27B v1 file): every MLP projection rotated GPTQ 4-bit, group 128; attention and DeltaNet
linears rotated RTN with clip search, group 128, 4-bit for v_proj, layer 0 and the last two layers, else 3-bit;
lm_head 4-bit rotated RTN; embed_tokens int8 per row; every rotated linear except lm_head carries a 2-stage
zero-angle Butterfly plate (the cartridge hook). The released 27B is a later v2 (attention requantized with GPTQ by
experiments/requant/build_v2.py on the MLX reference runner, Apple only); this 9B file is the v1 recipe.

Needs: the HS-OS v3 sources (--hsos-root, the folder that holds src/hsos_v3), its Python environment (torch with CUDA,
transformers with qwen3_5), the BF16 checkpoint and Salesforce/wikitext in the Hugging Face cache.

Phases (each resumable; `all` runs them in order):
  convert   HS-OS v3 layers, globals, pack and bit-exact verify into <work>/hsos3/
  ppl       WikiText-2 PPL on the exact 27B slice (first 1024 test tokens, windows of 512): dense BF16 streamed one
            layer at a time, and the quantized model.hsos3 on the GPU; plus three greedy chat samples
  wrap      lossless wrap into <out>/qwen3.5-9b.ecqf plus identity.ecpl and the tokenizer side files

Usage (one line, from the repository root, with the HS-OS environment's python):
  python -B experiments/qwen35_9b/build_9b.py --hsos-root PATH/TO/HS-OS --phase all
"""

from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("HF_DATASETS_OFFLINE", "1")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

REPO = Path(__file__).resolve().parents[2]
MODEL_ID = "Qwen/Qwen3.5-9B"
NAME = "qwen3.5-9b"
SIDECARS = ("config.json", "generation_config.json", "tokenizer.json", "tokenizer_config.json", "chat_template.jinja",
            "vocab.json", "merges.txt")
SAMPLES = [
    ("python_algorithm", "Write a Python function `merge_intervals(intervals)` that merges overlapping closed intervals and returns them sorted. Include a docstring and a short usage example.", 400),
    ("strict_json", "Return only a strict JSON object (no markdown fences, no extra text) describing a laptop with exactly these keys: \"brand\" (string), \"model\" (string), \"ram_gb\" (integer), \"price_usd\" (number), \"ports\" (array of strings).", 120),
    ("technical_explanation", "In about 4 sentences, explain what a KV cache is in transformer inference and why it speeds up autoregressive generation.", 200),
]


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def load_hsos(hsos_root: Path):
    src = hsos_root / "src"
    if not (src / "hsos_v3" / "convert_27b_v3.py").exists():
        sys.exit(f"[FAIL] no src/hsos_v3/convert_27b_v3.py under --hsos-root {hsos_root}")
    sys.path.insert(0, str(src))
    import hsos_v3.convert_27b_v3 as conv

    return conv


def phase_convert(conv, hsos_dir: Path, args) -> None:
    from transformers import AutoTokenizer

    from hsos_v3.stream_engine import StreamedModel

    conv.CKPT = hsos_dir
    conv.WORK = hsos_dir / "_work"
    conv.TORCH_DIR = hsos_dir / "torch"
    for d in (conv.CKPT, conv.WORK, conv.TORCH_DIR):
        d.mkdir(parents=True, exist_ok=True)
    sm = StreamedModel(model_id=MODEL_ID)
    tok = AutoTokenizer.from_pretrained(str(sm.snapshot), local_files_only=True)
    log(f"{MODEL_ID}: {sm.num_layers} layers, hidden {sm.hidden_size}, intermediate {sm.intermediate_size}")
    cargs = SimpleNamespace(mlp_bits="4", n_wiki=args.n_wiki, n_code=args.n_code, seq_len=args.seq_len,
                            heldout_per_source=args.heldout_per_source)
    t0 = time.time()
    conv.convert_layers(sm, tok, cargs)
    conv.convert_globals(sm)
    conv.pack(sm, cargs)
    conv.verify(sm)
    n = sm.num_layers
    sm.close()

    man_p, meta_p = hsos_dir / "manifest.json", hsos_dir / "hsos_v3_metadata.json"
    man = json.loads(man_p.read_text(encoding="utf-8"))
    man["hf_architecture"] = f"Qwen3_5ForCausalLM (text model of {MODEL_ID})"
    conv.atomic_json(man, man_p)
    meta = json.loads(meta_p.read_text(encoding="utf-8"))
    meta["attention"] = f"v2 rotated RTN, gs 128, 4-bit v_proj / layer 0 / layers >= {n - 2}, else 3-bit"
    conv.atomic_json(meta, meta_p)
    log(f"convert done in {(time.time() - t0) / 60:.1f} min; layers failing block gate: {meta['layers_failing_block_gate']}")


def compute_perplexity(model, tokenizer, text: str, device, max_tokens: int = 2048, seq_len: int = 256,
                       stride: int = 256) -> float:
    """Compute strided causal LM perplexity over a deterministic token budget."""
    import torch

    model.eval()
    enc = tokenizer(text, return_tensors="pt", add_special_tokens=False)
    input_ids = enc["input_ids"][:, :max_tokens]
    total_len = input_ids.shape[1]
    if total_len < 16:
        raise ValueError("Evaluation text tokenized to fewer than 16 tokens.")
    nll_sum = 0.0
    token_count = 0
    with torch.no_grad():
        for begin in range(0, total_len - 1, stride):
            end = min(begin + seq_len, total_len)
            chunk = input_ids[:, begin:end].to(device)
            if chunk.shape[1] < 2:
                continue
            out = model(input_ids=chunk, labels=chunk, use_cache=False)
            n_pred = chunk.shape[1] - 1
            nll_sum += float(out.loss.detach().float().item()) * n_pred
            token_count += n_pred
            if end == total_len:
                break
    avg_nll = nll_sum / max(token_count, 1)
    return float(math.exp(min(avg_nll, 20.0)))


def phase_ppl(hsos_dir: Path, results: Path) -> None:
    import torch
    from transformers import AutoTokenizer

    from hsos_v2.benchmark_v2 import load_official_wikitext2_test
    from hsos_v3.stream_engine import StreamedModel, free_memory, streamed_dense_ppl, v2_ppl_token_slice
    from hsos_v3.v3_model import load_hsos3_model

    out_p = results / "ppl.json"
    res = json.loads(out_p.read_text(encoding="utf-8")) if out_p.exists() else {}
    if "dense_bf16_ppl" not in res:
        sm = StreamedModel(model_id=MODEL_ID)
        tok = AutoTokenizer.from_pretrained(str(sm.snapshot), local_files_only=True)
        wins = v2_ppl_token_slice(tok, max_tokens=1024, seq_len=512, stride=512)
        t0 = time.time()
        res["dense_bf16_ppl"] = float(streamed_dense_ppl(sm, wins, log=log))
        res["dense_seconds"] = round(time.time() - t0, 1)
        res["windows"] = [list(w.shape) for w in wins]
        sm.close()
        free_memory()
        out_p.write_text(json.dumps(res, indent=2), encoding="utf-8")
        log(f"dense BF16 PPL {res['dense_bf16_ppl']:.4f}")

    torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    model, tok, _ = load_hsos3_model(hsos_dir, device="cuda")
    torch.cuda.synchronize()
    res["load_seconds"] = round(time.time() - t0, 1)
    res["vram_allocated_gib"] = round(torch.cuda.memory_allocated() / 2**30, 3)
    text, _ = load_official_wikitext2_test()
    t0 = time.time()
    res["ecq_ppl"] = float(compute_perplexity(model, tok, text, torch.device("cuda"), max_tokens=1024, seq_len=512, stride=512))
    res["ecq_ppl_seconds"] = round(time.time() - t0, 1)
    res["peak_vram_gib"] = round(torch.cuda.max_memory_allocated() / 2**30, 3)
    res["ppl_ratio"] = round(res["ecq_ppl"] / res["dense_bf16_ppl"], 4)
    log(f"EctoQuant PPL {res['ecq_ppl']:.4f} vs dense {res['dense_bf16_ppl']:.4f} (x{res['ppl_ratio']}), VRAM {res['vram_allocated_gib']} GiB")

    from transformers import GenerationConfig

    has_gen = (hsos_dir / "generation_config.json").exists()
    gen_cfg = GenerationConfig.from_pretrained(str(hsos_dir)) if has_gen else GenerationConfig(eos_token_id=tok.eos_token_id)
    gen_cfg.temperature = gen_cfg.top_p = gen_cfg.top_k = None
    model.generation_config = gen_cfg
    samples = []
    for name, prompt, max_new in SAMPLES:
        chat = tok.apply_chat_template([{"role": "user", "content": prompt}], tokenize=False, add_generation_prompt=True, enable_thinking=False)
        enc = tok(chat, return_tensors="pt", add_special_tokens=False).to("cuda")
        torch.cuda.synchronize()
        t0 = time.time()
        out = model.generate(**enc, max_new_tokens=max_new, do_sample=False)
        torch.cuda.synchronize()
        dt = time.time() - t0
        new = out[0, enc["input_ids"].shape[1]:]
        samples.append({"name": name, "prompt": prompt, "new_tokens": int(new.shape[0]), "seconds": round(dt, 2),
                        "tok_per_s": round(new.shape[0] / dt, 2), "text": tok.decode(new, skip_special_tokens=True)})
        log(f"sample {name}: {new.shape[0]} tokens in {dt:.1f} s")
    res["samples"] = samples
    res["gpu"] = torch.cuda.get_device_name(0)
    res["torch"] = torch.__version__
    out_p.write_text(json.dumps(res, indent=2), encoding="utf-8")
    del model
    free_memory()


def phase_wrap(hsos_dir: Path, out_dir: Path, results: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    torch_dir = hsos_dir / "torch"
    if torch_dir.exists() and (hsos_dir / "_work" / "verify.json").exists():
        shutil.rmtree(torch_dir)
        log("removed the intermediate torch/ tensors (verify already passed)")
    ecqf = out_dir / f"{NAME}.ecqf"
    cmd = [sys.executable, "-B", str(REPO / "python" / "wrap_ecqf.py"), "--src", str(hsos_dir / "model.hsos3"),
           "--out", str(ecqf), "--mode", "copy", "--min-free-gib", "5"]
    if not ecqf.exists():
        subprocess.run(cmd, check=True)
    for fn in SIDECARS:
        if (hsos_dir / fn).exists():
            shutil.copyfile(hsos_dir / fn, out_dir / fn)
    r = subprocess.run([sys.executable, "-B", str(REPO / "python" / "inspect_ecqf.py"), str(ecqf), "--deep"],
                       capture_output=True, text=True)
    (results / "inspect_deep.txt").write_text(r.stdout + r.stderr, encoding="utf-8")
    print(r.stdout[-3000:], r.stderr[-2000:], flush=True)
    if r.returncode != 0:
        sys.exit(f"[FAIL] inspect_ecqf --deep exit {r.returncode}")
    shutil.copyfile(hsos_dir / "hsos_v3_metadata.json", results / "hsos_v3_metadata.json")
    log(f"wrapped: {ecqf} ({ecqf.stat().st_size / 2**30:.3f} GiB)")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--hsos-root", type=Path, required=True, help="folder holding src/hsos_v3 (HS-OS v3 sources)")
    ap.add_argument("--phase", default="all", choices=["all", "convert", "ppl", "wrap"])
    ap.add_argument("--work", type=Path, default=REPO / "models" / f"{NAME}-hsos3", help="HS-OS v3 output folder")
    ap.add_argument("--out", type=Path, default=REPO / "models" / NAME, help="folder for the .ecqf and side files")
    ap.add_argument("--results", type=Path, default=REPO / "experiments" / "qwen35_9b" / "results")
    ap.add_argument("--n-wiki", type=int, default=64)
    ap.add_argument("--n-code", type=int, default=64)
    ap.add_argument("--seq-len", type=int, default=384)
    ap.add_argument("--heldout-per-source", type=int, default=16)
    a = ap.parse_args()
    conv = load_hsos(a.hsos_root.resolve())
    a.results.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    if a.phase in ("all", "convert"):
        phase_convert(conv, a.work.resolve(), a)
    if a.phase in ("all", "ppl"):
        phase_ppl(a.work.resolve(), a.results)
    if a.phase in ("all", "wrap"):
        phase_wrap(a.work.resolve(), a.out.resolve(), a.results)
    log(f"done in {(time.time() - t0) / 60:.1f} min")
    return 0


if __name__ == "__main__":
    sys.exit(main())
