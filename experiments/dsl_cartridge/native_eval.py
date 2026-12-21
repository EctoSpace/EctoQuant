#!/usr/bin/env python3
"""Real greedy decoding on the native runner (libectoquant, one process), scored by exact text and by execution.

  cartridge  the base model with a trained .ecpl cartridge, plain translation prompt (as deployed)
  incontext  the base model with no cartridge; the Toyl rules plus 3 worked training examples are put in the prompt
  base       the base model with no cartridge and the plain prompt (expected to fail: it has never seen Toyl)

  python3 -B experiments/dsl_cartridge/native_eval.py --mode cartridge --ecpl experiments/dsl_cartridge/work/adapters/TAG.ecpl --tag TAG
  python3 -B experiments/dsl_cartridge/native_eval.py --mode incontext --tag incontext

Never run while an MLX job uses the GPU.
"""

from __future__ import annotations

import argparse
import ctypes
import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.dont_write_bytecode = True
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT / "experiments/sct_probe"))
import common as C  # noqa: E402
import toyl  # noqa: E402

WORK = HERE / "work"
RESULTS = HERE / "results"
DYLIB = ROOT / "native/build/libectoquant.dylib"
SHOTS = ("train000", "train001", "train002")


def incontext_prompt(data: dict, row: dict) -> str:
    by_id = {r["id"]: r for r in data["train"]}
    parts = [toyl.SPEC, ""]
    for k in SHOTS:
        parts += [f"Example Python:\n```python\n{by_id[k]['python']}\n```\nExample Toyl:\n{by_id[k]['toyl']}", ""]
    parts.append(row["prompt"])
    return "\n".join(parts)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mode", choices=("cartridge", "incontext", "base"), required=True)
    ap.add_argument("--ecpl", type=Path)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--splits", default="test,ood")
    ap.add_argument("--limit", type=int, default=0, help="first N rows per split (0 = all)")
    a = ap.parse_args()
    data = json.loads((WORK / "data.json").read_text(encoding="utf-8"))
    ids = json.loads((WORK / "ids.json").read_text(encoding="utf-8"))["examples"]
    from transformers import AutoTokenizer

    hf = AutoTokenizer.from_pretrained(str(C.TOKDIR), local_files_only=True)

    def chat(p: str) -> list[int]:
        text = hf.apply_chat_template([{"role": "user", "content": p}], tokenize=False, add_generation_prompt=True, enable_thinking=False)
        return hf(text, add_special_tokens=False)["input_ids"]

    lib = ctypes.CDLL(str(DYLIB))
    lib.ecq_open.restype = ctypes.c_long
    lib.ecq_open.argtypes = [ctypes.c_char_p, ctypes.c_char_p, ctypes.c_char_p, ctypes.c_long]
    lib.ecq_load_cartridge.restype = ctypes.c_long
    lib.ecq_load_cartridge.argtypes = [ctypes.c_long, ctypes.c_char_p]
    lib.ecq_generate_ids.restype = ctypes.c_long
    lib.ecq_generate_ids.argtypes = [ctypes.c_long, ctypes.c_char_p, ctypes.c_long, ctypes.c_long, ctypes.c_char_p]
    lib.ecq_last_decode_tok_per_s.restype = ctypes.c_double
    lib.ecq_last_decode_tok_per_s.argtypes = [ctypes.c_long]
    lib.ecq_last_error.restype = ctypes.c_char_p
    h = lib.ecq_open(str(C.MODEL).encode(), None, str(C.TOKDIR).encode(), 4096)
    if h < 0:
        raise RuntimeError(lib.ecq_last_error().decode())
    ecpl = a.ecpl if a.mode == "cartridge" else C.IDENTITY
    if lib.ecq_load_cartridge(h, str(ecpl.resolve()).encode()) < 0:
        raise RuntimeError(lib.ecq_last_error().decode())
    tmp = WORK / "native_tmp.json"
    out = {"tag": a.tag, "mode": a.mode, "ecpl": C.rel(ecpl), "splits": {}}
    t_all = time.time()
    for split in a.splits.split(","):
        rows = data[split][:a.limit] if a.limit else data[split]
        res = []
        for r in rows:
            v = ids[r["id"]]
            prompt_ids = v["ids"][:v["P"]] if a.mode != "incontext" else chat(incontext_prompt(data, r))
            n_ref = len(v["ids"]) - v["P"]
            t0 = time.time()
            n = lib.ecq_generate_ids(h, " ".join(map(str, prompt_ids)).encode(), n_ref + 48, 0, str(tmp).encode())
            if n < 0:
                raise RuntimeError(lib.ecq_last_error().decode())
            g = json.loads(tmp.read_text(encoding="utf-8"))
            s = toyl.score(g["text"], r)
            res.append({"id": r["id"], **s, "new_tokens": n, "ref_tokens": n_ref, "prompt_tokens": len(prompt_ids),
                        "seconds": time.time() - t0, "text": g["text"]})
            print(f"{a.tag} {r['id']} exact={int(s['exact'])} exec={int(s['exec'])} {s['why'][:40]:40s} {n:4d} tok "
                  f"{time.time() - t0:5.1f} s", flush=True)
        out["splits"][split] = {"n": len(res), "exact": sum(x["exact"] for x in res), "exec": sum(x["exec"] for x in res),
                                "mean_prompt_tokens": sum(x["prompt_tokens"] for x in res) / len(res), "rows": res}
        print(f"{split}: exact {out['splits'][split]['exact']}/{len(res)}, exec {out['splits'][split]['exec']}/{len(res)}", flush=True)
    out["seconds"] = time.time() - t_all
    tmp.unlink(missing_ok=True)
    RESULTS.mkdir(parents=True, exist_ok=True)
    C.save_json(RESULTS / f"native_{a.tag}.json", out)
    lib.ecq_close(h)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
