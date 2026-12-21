#!/usr/bin/env python3
"""Layer-streamed FP32 reference for Qwen/Qwen4-35B-A3B (text path), using the official transformers 5.27 modules.

The BF16 checkpoint is 114 GB and the Mac has 48 GB, so the model is never built whole:
  * one decoder layer at a time is built on the meta device and filled from the safetensors files;
  * expert tensors (256 x 1024 x 2048 and 256 x 2048 x 512 per layer) stay memory-mapped BF16 and only the
    slices of experts that tokens pick are upcast to FP32 (same math as the eager expert loop);
  * the hashed n-gram table of layer 1 (128 shards of 1,250,028 x 128, 41 GB) stays memory-mapped and rows are
    gathered on demand;
  * all other weights and all activations are FP32 on CPU.

Modes:
  check   official Qwen4MoeTextModel.forward (layers 0-3, real weights) vs this streamed path on one short input.
  run     WikiText-2 test, non-overlapping windows of --seq tokens (no BOS; text = "\\n\\n".join(test rows)),
          tokenized with tokenizer-compat/tokenizer.json. Saves per-window NLL, final hidden states (f16) and the
          per-layer stream state of window 0 (f16) to --out.
  greedy  greedy continuation of --prompt for --n tokens (full recompute per token; slow, sanity only).

  envs/qwen4/bin/python -B experiments/qwen4/ref_stream.py check
  envs/qwen4/bin/python -B experiments/qwen4/ref_stream.py run --windows 32 --seq 512
  envs/qwen4/bin/python -B experiments/qwen4/ref_stream.py greedy --prompt "The capital of France is" --n 8
"""

from __future__ import annotations

import argparse
import json
import math
import struct
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

warnings.filterwarnings("ignore", message="The given NumPy array is not writable")

from transformers import AutoConfig  # noqa: E402
from transformers.masking_utils import create_compression_mask, create_recurrent_attention_mask  # noqa: E402
from transformers.models.qwen4_moe import modeling_qwen4_moe as Q  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
HF = ROOT / "models/qwen4-35b-a3b-hf"
PFX = "model.language_model."
torch.set_grad_enabled(False)


# ---------------------------------------------------------------- safetensors memory maps
class Shards:
    def __init__(self, root: Path):
        self.root = root
        self.wmap = json.loads((root / "model.safetensors.index.json").read_text())["weight_map"]
        self.headers: dict[str, tuple[int, dict]] = {}

    def _header(self, fname):
        if fname not in self.headers:
            with open(self.root / fname, "rb") as f:
                n = struct.unpack("<Q", f.read(8))[0]
                self.headers[fname] = (8 + n, json.loads(f.read(n)))
        return self.headers[fname]

    def keys(self, prefix):
        return [k for k in self.wmap if k.startswith(prefix)]

    def mmap(self, key) -> torch.Tensor:
        fname = self.wmap[key]
        base, hdr = self._header(fname)
        meta = hdr[key]
        a, b = meta["data_offsets"]
        dt = meta["dtype"]
        np_dt = {"BF16": np.uint16, "F32": np.float32, "I64": np.int64, "F16": np.float16}[dt]
        arr = np.memmap(self.root / fname, dtype=np_dt, mode="r", offset=base + a, shape=tuple(meta["shape"]))
        t = torch.from_numpy(arr)
        return t.view(torch.bfloat16) if dt == "BF16" else t

    def load(self, key, dtype=torch.float32) -> torch.Tensor:
        t = self.mmap(key)
        return t.to(dtype) if t.is_floating_point() else t.clone()


ST = Shards(HF)


# ---------------------------------------------------------------- lazy pieces
class LazyRows(nn.Module):
    """Stand-in for ngram_embedding: rows gathered from the 128 memory-mapped shards, upcast to FP32."""

    def __init__(self, prefix, n_rows_expected, dim):
        super().__init__()
        keys = sorted(ST.keys(prefix + "ngram_embedding.shard_"), key=lambda k: int(k.split("shard_")[1].split(".")[0]))
        self.parts = [ST.mmap(k) for k in keys]
        self.rows = self.parts[0].shape[0]
        assert all(p.shape == (self.rows, dim) for p in self.parts), "unequal n-gram shards"
        total = self.rows * len(self.parts)
        assert total == n_rows_expected, f"n-gram rows {total} != module {n_rows_expected}"
        self.weight = torch.empty(0)  # only .device is read by the caller

    def forward(self, ids):
        flat = ids.reshape(-1)
        out = torch.empty(flat.numel(), self.parts[0].shape[1], dtype=torch.float32)
        sh, rr = flat // self.rows, flat % self.rows
        for s in torch.unique(sh).tolist():
            m = sh == s
            out[m] = self.parts[s][rr[m]].float()
        return out.view(*ids.shape, -1)


def experts_forward(self, hidden_states, top_k_index, top_k_weights):
    """Eager expert loop of Qwen4MoeTextExperts with BF16 memory-mapped weights upcast per expert."""
    final = torch.zeros_like(hidden_states)
    mask = F.one_hot(top_k_index, num_classes=self.num_experts + 1).permute(2, 1, 0)
    hit = torch.greater(mask.sum(dim=(-1, -2)), 0).nonzero()
    for e in hit:
        e = int(e[0])
        if e == self.num_experts:
            continue
        pos, tok = torch.where(mask[e])
        x = hidden_states[tok]
        gate, up = F.linear(x, self.gate_up_proj[e].float()).chunk(2, dim=-1)
        h = F.linear(self.act_fn(gate) * up, self.down_proj[e].float())
        h = h * top_k_weights[tok, pos, None]
        final.index_add_(0, tok, h.to(final.dtype))
    return final


ORIG_EXPERTS_FORWARD = Q.Qwen4MoeTextExperts.forward
Q.Qwen4MoeTextExperts.forward = experts_forward


def text_config():
    cfg = AutoConfig.from_pretrained(HF)
    t = cfg.get_text_config()
    t._attn_implementation = "eager"
    if hasattr(t, "_experts_implementation"):
        t._experts_implementation = "eager"
    return t


def fill(module: nn.Module, prefix: str):
    """Assign every parameter and persistent buffer of a meta-built module from the checkpoint."""
    sd = {}
    for name, _ in list(module.named_parameters()) + list(module.named_buffers()):
        key = prefix + name
        if ".experts." in key:
            sd[name] = nn.Parameter(ST.mmap(key), requires_grad=False)
        else:
            t = ST.load(key)
            sd[name] = nn.Parameter(t, requires_grad=False) if t.is_floating_point() else t
    missing, unexpected = module.load_state_dict(sd, strict=False, assign=True)
    left = [n for n, p in list(module.named_parameters()) + list(module.named_buffers()) if p.is_meta]
    assert not left and not unexpected, (left, unexpected)


def build_layer(cfg, i):
    with torch.device("meta"):
        layer = Q.Qwen4MoeTextDecoderLayer(cfg, i)
    if layer.ple is not None:
        emb = layer.ple.ple_embedding
        n = emb.ngram_embedding.num_embeddings
        emb.ngram_embedding = LazyRows(f"{PFX}layers.{i}.ple.ple_embedding.", n, emb.ngram_embedding.embedding_dim)
    fill(layer, f"{PFX}layers.{i}.")
    return layer.eval()


def build_misc(cfg):
    rot = Q.Qwen4MoeTextRotaryEmbedding(config=cfg)
    with torch.device("meta"):
        mixer = Q.Qwen4MoeTextGatedResidual(cfg, use_combine=False)
    fill(mixer, PFX + "hyper_connection_mixer.")
    return rot, mixer.eval()


# ---------------------------------------------------------------- streamed forward pieces (mirror Qwen4MoeTextModel.forward)
def prepare(cfg, ids, rot):
    B, T = ids.shape
    x = torch.empty(B, T, cfg.hidden_size)
    emb = ST.mmap(PFX + "embed_tokens.weight")
    x[:] = emb[ids.reshape(-1)].float().view(B, T, -1)
    pos = torch.arange(T).view(1, 1, -1).expand(4, B, -1)[1:]
    masks = {
        "indexed_attention": create_compression_mask(config=cfg, inputs_embeds=x, attention_mask=None, cache=None),
        "linear_attention": create_recurrent_attention_mask(config=cfg, inputs_embeds=x, attention_mask=None, cache=None),
    }
    conv_mask = masks.get("linear_attention")
    ple_ids = ids
    if cfg.ple_layer_ids and conv_mask is not None:
        eos = cfg.eos_token_id[0] if isinstance(cfg.eos_token_id, list) else cfg.eos_token_id
        ple_ids = torch.where(conv_mask.bool(), ids, eos)
    pe = rot(x, pos)
    return x.repeat(1, 1, cfg.hc_count), dict(position_embeddings=pe, attention_mask=masks["indexed_attention"],
                                               conv_mask=conv_mask, cache=None, ple_input_ids=ple_ids)


def logits_of(h):
    W = ST.mmap("lm_head.weight")
    out = []
    for a in range(0, W.shape[0], 16384):
        out.append(h @ W[a:a + 16384].float().T)
    return torch.cat(out, -1)


def stream(cfg, ids, layers=None, keep_states=False):
    """Full streamed forward for a small batch; returns final hidden (after mixer)."""
    rot, mixer = build_misc(cfg)
    h, kw = prepare(cfg, ids, rot)
    states = []
    for i in range(cfg.num_hidden_layers if layers is None else layers):
        layer = build_layer(cfg, i)
        h = layer(h, **kw)
        if keep_states:
            states.append(h.clone())
        del layer
    return mixer(h), states


# ---------------------------------------------------------------- modes
def cmd_check(a):
    cfg = text_config()
    n = 4
    torch.manual_seed(0)
    ids = torch.randint(1000, 200000, (1, 48))
    ours, _ = stream(cfg, ids, layers=n)
    cfg2 = text_config()
    cfg2.num_hidden_layers = n
    cfg2.layer_types = cfg2.layer_types[:n]
    with torch.device("meta"):
        model = Q.Qwen4MoeTextModel(cfg2)
    emb = model.layers[1].ple.ple_embedding
    emb.ngram_embedding = LazyRows(f"{PFX}layers.1.ple.ple_embedding.", emb.ngram_embedding.num_embeddings,
                                   emb.ngram_embedding.embedding_dim)
    for name, mod in [("embed_tokens", model.embed_tokens), ("hyper_connection_mixer", model.hyper_connection_mixer)]:
        fill(mod, PFX + name + ".")
    for i in range(n):
        fill(model.layers[i], f"{PFX}layers.{i}.")
    model.rotary_emb = Q.Qwen4MoeTextRotaryEmbedding(config=cfg2)
    model.eval()
    ref = model(input_ids=ids).last_hidden_state
    d = (ours - ref).abs().max().item()
    rel = d / ref.abs().max().item()
    print(json.dumps({"layers": n, "max_abs_diff": d, "max_rel": rel, "ref_absmax": ref.abs().max().item()}))
    if rel > 1e-5:
        sys.exit("streamed path differs from the official forward")
    ex = model.layers[3].mlp.experts
    x = torch.randn(64, cfg.hidden_size)
    w, idx = torch.softmax(torch.randn(64, 8), -1), torch.stack([torch.randperm(256)[:8] for _ in range(64)])
    mine = experts_forward(ex, x, idx, w)
    ex.gate_up_proj = nn.Parameter(ex.gate_up_proj.float(), requires_grad=False)
    ex.down_proj = nn.Parameter(ex.down_proj.float(), requires_grad=False)
    orig = ORIG_EXPERTS_FORWARD(ex, x, idx, w)
    de = (mine - orig).abs().max().item()
    print(json.dumps({"experts_patch_vs_original_max_abs": de}))
    if de > 1e-5 * orig.abs().max().item():
        sys.exit("expert patch differs from the original")
    print("check OK")


def tokenizer():
    from tokenizers import Tokenizer
    return Tokenizer.from_file(str(HF / "tokenizer-compat/tokenizer.json"))


def cmd_greedy(a):
    cfg = text_config()
    tok = tokenizer()
    ids = tok.encode(a.prompt, add_special_tokens=False).ids
    for _ in range(a.n):
        t0 = time.time()
        h, _ = stream(cfg, torch.tensor([ids]))
        nxt = int(logits_of(h[0, -1:]).argmax())
        ids.append(nxt)
        print(f"{time.time() - t0:6.1f}s  {tok.decode(ids)!r}", flush=True)


def cmd_run(a):
    from datasets import load_dataset
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    cfg = text_config()
    ds = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")
    all_ids = tokenizer().encode("\n\n".join(ds["text"]), add_special_tokens=False).ids
    nwin = len(all_ids) // a.seq if a.windows <= 0 else min(a.windows, len(all_ids) // a.seq)
    ids = torch.tensor(all_ids[: nwin * a.seq]).view(nwin, a.seq)
    meta = {"model": "Qwen/Qwen4-35B-A3B", "tokens_total": len(all_ids), "windows": nwin, "seq": a.seq,
            "text": "\\n\\n.join(wikitext-2-raw-v1 test)", "bos": False, "compute": "fp32 cpu, bf16 weights upcast",
            "transformers": __import__("transformers").__version__, "torch": torch.__version__}
    print(json.dumps(meta), flush=True)
    rot, mixer = build_misc(cfg)
    D = cfg.hc_count * cfg.hidden_size
    state = np.lib.format.open_memmap(out / "state.npy", mode="w+", dtype=np.float32, shape=(nwin, a.seq, D))
    kws = []
    for s in range(0, nwin, a.batch):
        h, kw = prepare(cfg, ids[s:s + a.batch], rot)
        state[s:s + a.batch] = h.numpy()
        kws.append(kw)
    w0 = []
    t_all = time.time()
    for i in range(cfg.num_hidden_layers):
        t0 = time.time()
        layer = build_layer(cfg, i)
        for bi, s in enumerate(range(0, nwin, a.batch)):
            h = torch.from_numpy(np.array(state[s:s + a.batch]))
            h = layer(h, **kws[bi])
            state[s:s + a.batch] = h.numpy()
        w0.append(np.array(state[0], dtype=np.float16))
        del layer
        print(f"layer {i:2d} {cfg.layer_types[i]:17s} {time.time() - t0:7.1f}s", flush=True)
    np.save(out / "window0_layer_states_f16.npy", np.stack(w0))
    nll, hid = [], np.zeros((nwin, a.seq, cfg.hidden_size), np.float16)
    for s in range(0, nwin, a.batch):
        h = mixer(torch.from_numpy(np.array(state[s:s + a.batch])))
        hid[s:s + a.batch] = h.numpy().astype(np.float16)
        for j in range(h.shape[0]):
            lg = logits_of(h[j, :-1])
            nll.append(F.cross_entropy(lg, ids[s + j, 1:], reduction="sum").item())
    np.save(out / "final_hidden_f16.npy", hid)
    tok_count = nwin * (a.seq - 1)
    res = dict(meta, nll_per_window=nll, mean_nll=sum(nll) / tok_count, ppl=math.exp(sum(nll) / tok_count),
               seconds=round(time.time() - t_all, 1))
    (out / "summary.json").write_text(json.dumps(res, indent=1))
    print(json.dumps({k: res[k] for k in ("windows", "seq", "mean_nll", "ppl", "seconds")}))


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("check")
    g = sub.add_parser("greedy")
    g.add_argument("--prompt", default="The capital of France is")
    g.add_argument("--n", type=int, default=8)
    r = sub.add_parser("run")
    r.add_argument("--windows", type=int, default=32)
    r.add_argument("--seq", type=int, default=512)
    r.add_argument("--batch", type=int, default=4)
    r.add_argument("--out", default=str(ROOT / "experiments/qwen4/work/ref"))
    a = p.parse_args()
    {"check": cmd_check, "greedy": cmd_greedy, "run": cmd_run}[a.cmd](a)


if __name__ == "__main__":
    main()
