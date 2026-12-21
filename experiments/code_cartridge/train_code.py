"""Coding cartridge A/B: Butterfly plate vs LoRA on a small code model, MBPP data.

Both arms see the same examples in the same order (seed), the same steps, schedule,
optimizer and clipping; the base weights stay frozen. The loss covers the completion
tokens only (the reference code plus the end-of-turn token).

  lora       PEFT LoRA on q/k/v/o_proj, r 64, alpha 128, dropout 0.1 (as the audio A/B)
  cartridge  experiments/audio_cartridge/plate.py, strides (64, 1), on the same linears

Usage (one line):
  python train_code.py --model Qwen/Qwen2.5-Coder-1.5B-Instruct --data <mbpp.jsonl> --split all --arm cartridge --lr 1e-2 --out <run dir>
"""
import argparse
import hashlib
import json
import math
import random
import sys
import time
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "audio_cartridge"))
from mbpp_common import chat_prompt, clean_code, load  # noqa: E402
from plate import Cartridge  # noqa: E402

TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj"]


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def encode(tok, rows, max_len):
    out = []
    for r in rows:
        p = tok(chat_prompt(tok, r), add_special_tokens=False)["input_ids"]
        c = tok(clean_code(r["code"]) + "<|im_end|>", add_special_tokens=False)["input_ids"]
        ids = (p + c)[:max_len]
        lab = ([-100] * len(p) + c)[:max_len]
        out.append((ids, lab))
    return out


def collate(batch, pad_id):
    n = max(len(i) for i, _ in batch)
    ids = torch.full((len(batch), n), pad_id, dtype=torch.long)
    lab = torch.full((len(batch), n), -100, dtype=torch.long)
    att = torch.zeros((len(batch), n), dtype=torch.long)
    for k, (i, l) in enumerate(batch):
        ids[k, : len(i)] = torch.tensor(i)
        lab[k, : len(l)] = torch.tensor(l)
        att[k, : len(i)] = 1
    return ids, lab, att


@torch.no_grad()
def dev_loss(model, tok, a):
    """Teacher-forced loss on the reference code of a held-out split (token mean). Scores only; executes nothing."""
    model.eval()
    data = encode(tok, load(a.data, a.eval_split), a.max_len)
    tot, n = 0.0, 0
    for m in range(0, len(data), a.micro_batch):
        part = data[m: m + a.micro_batch]
        ids, lab, att = collate(part, tok.pad_token_id)
        k = sum(sum(t != -100 for t in l[1:]) for _, l in part)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            tot += model(input_ids=ids.cuda(), attention_mask=att.cuda(), labels=lab.cuda()).loss.item() * k
        n += k
    model.train()
    return tot / n


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--split", default="all", choices=["all", "fit"])
    ap.add_argument("--arm", required=True, choices=["lora", "cartridge"])
    ap.add_argument("--lr", type=float, required=True)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--batch", type=int, default=8, help="examples per optimizer step")
    ap.add_argument("--micro-batch", type=int, default=4, help="examples per forward pass (memory only; same step)")
    ap.add_argument("--warmup-frac", type=float, default=0.1)
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--max-grad-norm", type=float, default=1.0)
    ap.add_argument("--max-len", type=int, default=1024)
    ap.add_argument("--rank", type=int, default=64)
    ap.add_argument("--alpha", type=int, default=128)
    ap.add_argument("--dropout", type=float, default=0.1)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", required=True)
    ap.add_argument("--eval-split", default="", choices=["", "dev"], help="teacher-forced loss on this split after training (LR choice)")
    ap.add_argument("--max-steps", type=int, default=0, help="stop after this many steps (smoke); the schedule still uses --epochs")
    a = ap.parse_args()
    if a.eval_split and a.split != "fit":
        raise SystemExit("--eval-split dev needs --split fit (dev is part of the 'all' training split)")

    from transformers import AutoModelForCausalLM, AutoTokenizer

    random.seed(a.seed)
    torch.manual_seed(a.seed)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    tok = AutoTokenizer.from_pretrained(a.model)
    model = AutoModelForCausalLM.from_pretrained(a.model, torch_dtype=torch.bfloat16).cuda()
    model.config.use_cache = False
    for p in model.parameters():
        p.requires_grad_(False)
    # Keeps a 16 GB card well clear of its limit; non-reentrant mode needs no input grads with a frozen base.
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

    if a.arm == "lora":
        from peft import LoraConfig, get_peft_model

        model = get_peft_model(model, LoraConfig(r=a.rank, lora_alpha=a.alpha, lora_dropout=a.dropout,
                                                 target_modules=TARGETS, task_type="CAUSAL_LM"))
        trainable = [p for p in model.parameters() if p.requires_grad]
        cart = None
    else:
        cart = Cartridge.from_root(model, targets=TARGETS).cuda()
        n_inst = cart.install(model, targets=TARGETS)
        trainable = list(cart.parameters())
        print(f"[INFO] plate on {n_inst} linears")
    n_trainable = sum(p.numel() for p in trainable)
    print(f"[INFO] arm {a.arm}, trainable {n_trainable:,} params, lr {a.lr}")

    rows = load(a.data, a.split)
    data = encode(tok, rows, a.max_len)
    steps_per_epoch = math.ceil(len(data) / a.batch)
    total = steps_per_epoch * a.epochs
    warm = max(1, int(total * a.warmup_frac))
    opt = torch.optim.AdamW(trainable, lr=a.lr, weight_decay=a.weight_decay)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / warm if s < warm else 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, total - warm))))

    model.train()
    log, step, t0 = [], 0, time.time()
    for ep in range(a.epochs):
        order = list(range(len(data)))
        random.Random(a.seed * 7919 + ep).shuffle(order)
        ep_loss = []
        for b in range(0, len(order), a.batch):
            full = [data[i] for i in order[b: b + a.batch]]
            n_tok = sum(sum(t != -100 for t in l[1:]) for _, l in full)  # tokens that carry loss (labels shift by one)
            loss_sum = 0.0
            for m in range(0, len(full), a.micro_batch):
                part = full[m: m + a.micro_batch]
                ids, lab, att = collate(part, tok.pad_token_id)
                part_tok = sum(sum(t != -100 for t in l[1:]) for _, l in part)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    mb = model(input_ids=ids.cuda(), attention_mask=att.cuda(), labels=lab.cuda()).loss
                (mb * part_tok / n_tok).backward()  # token-weighted, so the step equals one full-batch mean
                loss_sum += mb.item() * part_tok
            loss = torch.tensor(loss_sum / n_tok)
            torch.nn.utils.clip_grad_norm_(trainable, a.max_grad_norm)
            opt.step()
            sched.step()
            opt.zero_grad(set_to_none=True)
            ep_loss.append(loss.item())
            step += 1
            if a.max_steps and step >= a.max_steps:
                break
        if a.max_steps and step >= a.max_steps:
            log.append({"epoch": ep + 1, "loss": sum(ep_loss) / len(ep_loss), "partial": True})
            print(f"[SMOKE] stopped at step {step} ({time.time() - t0:.0f} s)", flush=True)
            break
        log.append({"epoch": ep + 1, "loss": sum(ep_loss) / len(ep_loss)})
        print(f"[EPOCH {ep + 1}] loss {log[-1]['loss']:.4f} ({time.time() - t0:.0f} s)", flush=True)
    train_s = time.time() - t0
    eval_loss = dev_loss(model, tok, a) if a.eval_split else None
    if eval_loss is not None:
        print(f"[EVAL] {a.eval_split} completion loss {eval_loss:.4f}", flush=True)

    if a.arm == "lora":
        model.save_pretrained(out / "lora")
        adapter = out / "lora" / "adapter_model.safetensors"
    else:
        adapter = out / "plate.safetensors"
        cart.save(str(adapter), extra={"base_model": a.model, "lr": str(a.lr), "seed": str(a.seed)})
    summary = {
        "arm": a.arm, "model": a.model, "split": a.split, "n_examples": len(data), "epochs": a.epochs,
        "batch": a.batch, "micro_batch": a.micro_batch, "gradient_checkpointing": True, "steps": step, "lr": a.lr, "warmup_steps": warm, "weight_decay": a.weight_decay,
        "max_grad_norm": a.max_grad_norm, "seed": a.seed, "trainable_params": n_trainable,
        "lora": {"r": a.rank, "alpha": a.alpha, "dropout": a.dropout} if a.arm == "lora" else None,
        "targets": TARGETS, "train_seconds": round(train_s, 1), "peak_vram_gb": round(torch.cuda.max_memory_allocated() / 2**30, 2),
        "adapter": adapter.name, "adapter_bytes": adapter.stat().st_size, "adapter_sha256": sha256(adapter),
        "loss_by_epoch": log, "eval_split": a.eval_split or None, "eval_completion_loss": eval_loss,
    }
    (out / "train_summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    print(f"[DONE] {a.arm}: {train_s:.0f} s, adapter {summary['adapter_bytes']:,} B, sha256 {summary['adapter_sha256']}")


if __name__ == "__main__":
    main()
