#!/usr/bin/env python3
"""Collect the statistics the plane probe needs from a small causal LM. No adapter is trained here.

For a few linears (attention q and o, MLP up and down in chosen layers) this saves:
  W        the weight, out x in
  sig_wa   second moment E[x x^T] of the linear's input on general text, selection split (WikiText-2 train)
  sig_wb   the same on a held-out general split (WikiText-2 test)
  sig_py   the same on Python source text (the standard library of the running interpreter), never used for selection
  gr_a     dL/dW of the Toyl translation loss on one half of the Toyl training programs (selection half)
  gr_b     the same on the other half (held-out half)
  dtask    diagonal of the input second moment on the Toyl prompts
Position 0 of every sequence is left out of the second moments: windows cut from running text start at an arbitrary
token, and the first position of a causal LM carries activations that no later position has.

All paths come from arguments or from the Hugging Face cache; nothing is downloaded (local files only).
Reading the WikiText parquet files needs pyarrow on the Python path.
"""

from __future__ import annotations

import argparse
import glob
import os
import sys
import sysconfig
import time
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "dsl_cartridge"))
import toyl  # noqa: E402

KINDS = {"q": ("self_attn", "q_proj"), "o": ("self_attn", "o_proj"), "up": ("mlp", "up_proj"), "down": ("mlp", "down_proj")}


class Cov:
    """Accumulates the input second moment of one linear through a forward pre-hook."""

    def __init__(self, mod) -> None:
        self.S, self.n, self.mode = None, 0, "off"
        mod.register_forward_pre_hook(self.hook)

    def hook(self, mod, inp) -> None:
        if self.mode == "off":
            return
        x = inp[0].detach()
        x = x[:, 1:, :].reshape(-1, x.shape[-1]).double()
        s = x.T @ x if self.mode == "full" else (x * x).sum(0)
        self.S = s if self.S is None else self.S + s
        self.n += x.shape[0]

    def take(self) -> torch.Tensor:
        out = (self.S / self.n).float().cpu()
        self.S, self.n = None, 0
        return out


def wiki_text(wiki_dir: str, split: str) -> str:
    import pandas as pd
    hits = sorted(glob.glob(os.path.join(wiki_dir, "**", "wikitext-2-raw-v1", f"{split}-*.parquet"), recursive=True))
    if not hits:
        raise SystemExit(f"no WikiText-2 {split} parquet under {wiki_dir}")
    return "".join(pd.read_parquet(hits[0])["text"].tolist())


def python_text(n_chars: int) -> str:
    """Source files of the standard library, in name order, as a second kind of general text."""
    lib = sysconfig.get_paths()["stdlib"]
    parts, total = [], 0
    for f in sorted(glob.glob(os.path.join(lib, "*.py"))):
        if not 8000 <= os.path.getsize(f) <= 120000:
            continue
        try:
            t = Path(f).read_text(encoding="utf-8")
        except (UnicodeDecodeError, OSError):
            continue
        parts.append(t)
        total += len(t)
        if total >= n_chars:
            break
    return "\n\n".join(parts)


def windows(tok, text: str, length: int, count: int) -> torch.Tensor:
    ids = tok(text[: count * length * 12], add_special_tokens=False)["input_ids"]
    if len(ids) < count * length:
        raise SystemExit(f"text too short: {len(ids)} tokens, need {count * length}")
    return torch.tensor(ids[: count * length]).view(count, length)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="HuggingFaceTB/SmolLM2-1.7B-Instruct")
    ap.add_argument("--wiki-dir", default=str(Path(os.environ.get("HF_HOME", Path.home() / ".cache" / "huggingface")) / "hub" / "datasets--Salesforce--wikitext"))
    ap.add_argument("--work", default=str(HERE / "work"))
    ap.add_argument("--layers", default="3,9,15,21")
    ap.add_argument("--kinds", default="q,o,up,down")
    ap.add_argument("--win", type=int, default=512)
    ap.add_argument("--n-sel", type=int, default=160, help="general-text windows for the selection split")
    ap.add_argument("--n-eval", type=int, default=96, help="windows for each held-out split")
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()

    from transformers import AutoModelForCausalLM, AutoTokenizer

    t0 = time.time()
    tok = AutoTokenizer.from_pretrained(a.model, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(a.model, torch_dtype=torch.float32, local_files_only=True).to(a.device).eval()
    for p in model.parameters():
        p.requires_grad_(False)
    probes = {}
    for layer in [int(s) for s in a.layers.split(",")]:
        for kind in a.kinds.split(","):
            mod = getattr(getattr(model.model.layers[layer], KINDS[kind][0]), KINDS[kind][1])
            probes[f"L{layer:02d}_{kind}"] = (mod, Cov(mod))
    print(f"model loaded in {time.time() - t0:.0f} s, probing {len(probes)} linears", flush=True)

    store = {k: {"W": m.weight.detach().float().cpu()} for k, (m, _) in probes.items()}
    texts = {"sig_wa": (wiki_text(a.wiki_dir, "train"), a.n_sel), "sig_wb": (wiki_text(a.wiki_dir, "test"), a.n_eval),
             "sig_py": (python_text(a.n_eval * a.win * 12), a.n_eval)}
    for key, (text, count) in texts.items():
        ids = windows(tok, text, a.win, count)
        for _, c in probes.values():
            c.mode = "full"
        t = time.time()
        with torch.no_grad():
            for b in range(0, count, a.batch):
                model.model(input_ids=ids[b:b + a.batch].to(a.device))
        for k, (_, c) in probes.items():
            store[k][key] = c.take()
        print(f"{key}: {count} windows of {a.win} tokens, {time.time() - t:.0f} s", flush=True)

    rows = toyl.build()["train"]
    halves = {"a": rows[0::2], "b": rows[1::2]}
    for _, c in probes.values():
        c.mode = "diag"
    for m, _ in probes.values():
        m.weight.requires_grad_(True)
    for half, part in halves.items():
        t, tot = time.time(), 0.0
        for row in part:
            p = tok.apply_chat_template([{"role": "user", "content": row["prompt"]}], tokenize=False, add_generation_prompt=True)
            P = tok(p, add_special_tokens=False)["input_ids"]
            T = tok(row["toyl"] + "<|im_end|>", add_special_tokens=False)["input_ids"]
            ids = torch.tensor([P + T], device=a.device)
            logits = model(input_ids=ids).logits[0, len(P) - 1:-1]
            loss = torch.nn.functional.cross_entropy(logits.float(), ids[0, len(P):])
            loss.backward()
            tot += loss.item()
        for k, (m, c) in probes.items():
            store[k][f"gr_{half}"] = (m.weight.grad / len(part)).float().cpu()
            m.weight.grad = None
            d = c.take()
            store[k]["dtask"] = d if half == "a" else (store[k]["dtask"] + d) / 2
            store[k][f"loss_{half}"] = tot / len(part)
        print(f"toyl half {half}: {len(part)} programs, mean loss {tot / len(part):.4f}, {time.time() - t:.0f} s, "
              f"peak VRAM {torch.cuda.max_memory_allocated() / 2 ** 30:.1f} GiB", flush=True)

    out = Path(a.work) / "stats"
    out.mkdir(parents=True, exist_ok=True)
    for k, d in store.items():
        torch.save(d, out / f"{k}.pt")
    print(f"wrote {len(store)} files to {out}, total {time.time() - t0:.0f} s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
