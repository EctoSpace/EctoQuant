"""Greedy completions for MBPP problems, one JSONL per arm. Generation only: nothing is executed here.

Usage (one line):
  python gen_code.py --model Qwen/Qwen2.5-Coder-1.5B-Instruct --data <mbpp.jsonl> --split test --arm lora --adapter <run>/lora --out <arm.jsonl>
"""
import argparse
import json
import sys
import time
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "audio_cartridge"))
from mbpp_common import chat_prompt, load  # noqa: E402
from plate import Cartridge  # noqa: E402

TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj"]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--split", default="test", choices=["test", "dev"])
    ap.add_argument("--arm", required=True, choices=["base", "lora", "cartridge"])
    ap.add_argument("--adapter", default="")
    ap.add_argument("--out", required=True)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--max-new", type=int, default=512)
    a = ap.parse_args()

    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(a.model, padding_side="left")
    model = AutoModelForCausalLM.from_pretrained(a.model, torch_dtype=torch.bfloat16).cuda().eval()
    if a.arm == "lora":
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, a.adapter).eval()
    elif a.arm == "cartridge":
        cart = Cartridge.load(a.adapter).cuda()
        print(f"[INFO] plate on {cart.install(model, targets=TARGETS)} linears")
    elif a.adapter:
        raise SystemExit("base arm takes no adapter")

    rows = load(a.data, a.split)
    t0 = time.time()
    with open(a.out, "w", encoding="utf-8") as f:
        for b in range(0, len(rows), a.batch):
            chunk = rows[b: b + a.batch]
            enc = tok([chat_prompt(tok, r) for r in chunk], return_tensors="pt", padding=True, add_special_tokens=False).to("cuda")
            with torch.no_grad():
                gen = model.generate(**enc, do_sample=False, max_new_tokens=a.max_new, pad_token_id=tok.pad_token_id)
            for r, g in zip(chunk, gen[:, enc["input_ids"].shape[1]:]):
                f.write(json.dumps({"task_id": r["task_id"], "completion": tok.decode(g, skip_special_tokens=True)}) + "\n")
            print(f"[GEN] {min(b + a.batch, len(rows))}/{len(rows)} ({time.time() - t0:.0f} s)", flush=True)
    print(f"[DONE] {a.arm} {a.split}: {len(rows)} completions in {time.time() - t0:.0f} s -> {a.out}")


if __name__ == "__main__":
    main()
