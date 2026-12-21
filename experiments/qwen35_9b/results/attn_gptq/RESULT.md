# Qwen3.5-9B attention GPTQ: result (2026-12-19, M4 Pro 48 GB)

Plan and pass/fail criteria, written before the first GPTQ number: `PLAN.md` (with an addendum on the roundtrip gate,
also written before quantizing). Script: `experiments/qwen35_9b/attn_gptq.py`. Numbers are measured and come from a JSON file in this folder or in `reports/qwen35_9b_eval/`, except where a line
says derived (ratios and shares computed from those files).

## What changed

The 104 attention and DeltaNet linears of the published 9B (`f566de22...`) were requantized from the original BF16
weights (`Qwen/Qwen3.5-9B`, all four shards hash-checked against Hugging Face) with rotated GPTQ instead of rotated RTN,
at the bits the file already stores (3-bit, 4-bit for v_proj, layer 0 and layers 30-31), with the same rotations. Every
other tensor is copied byte for byte. Calibration: the 96 x 384 sequences of the 27B v2 build (64 WikiText-2 train, 32
Python stdlib; sha256 `aeecdcd4...`), which decode to the same text and the same ids under the 9B tokenizer. Hessians
from dense BF16 propagation. Quantization took 631 s.

New file (local only, `models/qwen3.5-9b-attngptq/qwen3.5-9b-attngptq.ecqf`, gitignored): 5,017,177,600 bytes (256 more
than the published file, a longer manifest), fingerprint `48082950afb730d011270fa401d0f6390732a55aeabb24c950ab80b958167364`,
`inspect_ecqf.py --deep` PASS (1,038 per-tensor hashes, 10,562 checks, 0 failed). Same sidecars as the published file.

Replacement (2026-12-19): the evaluated build was rewritten as `models/qwen3.5-9b/qwen3.5-9b.ecqf` with
`SOURCE_DATE_EPOCH=1797681600` and the BF16 revision recorded in `ecqf.source.attention_from`. Only the manifest changed:
5,017,177,728 bytes, the same fingerprint `48082950...` and tensor region `20775414...` (`write.json`), file SHA-256
`3c14fdb13c9b366107ff6a23138f8470b4bd008431eec7630e59047259d0ce15`, reproduced byte for byte by a second `write`.
`identity.ecpl` (`wrap_ecqf.py --mode none`, same epoch): 4,652 bytes, SHA-256
`d4861ec787d39a40abc71f9282c991cc562c19ce555c42bc9610b37a3aa6ca6f`. The first published build is kept locally as
`models/qwen3.5-9b-f566de22/` and is the `SRC` of `attn_gptq.py`.

## Gates

| Gate | Result |
|---|---|
| refcheck | PASS: MLX reference vs native per-window NLL on the published file, worst relative difference 4.0e-7 (gate 1e-4) |
| selftest | PASS: identity write reproduces fingerprint, tensor-region hash, data end and every data byte |
| roundtrip | Not exact as written: seeds and blocks match in all 17 modules, code words match in 99.99933% to 99.99999%; float differences between the CUDA build and this CPU rerun, the same pattern the 27B v2 roundtrip showed (see `PLAN.md` addendum) |

## Results

**Subset, MLX reference, paired** (first 48 windows of the full split, 24,528 predictions; `subset_*.json`):

| arm | PPL | ratio to shipped | 95% interval | windows lower |
|---|---|---|---|---|
| shipped (RTN codes) | 9.8775 | 1 | | |
| gptq | 9.2665 | 0.9381 | [0.9310, 0.9455] | 48/48 |
| bf16attn (upper bound) | 9.1234 | 0.9236 | [0.9164, 0.9306] | 48/48 |

Attention explains a large part of the 9B's gap, and GPTQ recovers about 81% of what dense BF16 attention recovers
(derived: (1 - 0.9381) / (1 - 0.9236)).

What is left with perfect attention (derived, cross-runner: MLX reference arms against the llama.cpp BF16 GGUF run on
the same 48 windows): shipped 1.1087, gptq 1.0401, bf16attn 1.0240. So about +2.4% would remain even with dense BF16
attention; the rest of the gap sits in the MLP, the int8 embedding or the 4-bit head, not in attention.

The written file holds the evaluated codes: the native runner on the new file and the MLX `gptq` arm agree on all 48
windows (worst relative NLL difference 8.2e-7).

**Primary: full WikiText-2 test split, native Metal runner** (289,618 predictions, `ids_sha256 97b57c6b...`, same as the
published run; `ppl/ectoquant_native_qwen3_5_9b_attngptq__full.json`):

| file | PPL | against BF16 | ratio to this file's GPTQ build, paired, 95% interval |
|---|---|---|---|
| BF16 GGUF | 9.725 | baseline | |
| llama.cpp `IQ4_XS` (4.81 GiB) | 9.825 | +1.0% | gptq / IQ4_XS 1.0287 [1.0268, 1.0306] |
| llama.cpp `Q4_K_M` (5.29 GiB) | 9.871 | +1.5% | gptq / Q4_K_M 1.0239 [1.0221, 1.0258] |
| EctoQuant published (4.67 GiB) | 10.750 | +10.5% | |
| **EctoQuant attention GPTQ (4.67 GiB)** | **10.108** | **+3.9%** | **gptq / published 0.9402 [0.9380, 0.9425], 561 of 567 windows lower** |

**Tasks** (`benchmarks/real_tasks.py`, same items, dataset revision and seed as the published run, greedy, reasoning off;
`tasks/*.json`). Settings check: the published file rerun today on 6 items per suite (`--limit 6`) gives identical
`output_ids` and reference NLL on all 12 items, so the paired counts compare the files, not two setups.

| suite | GPTQ build | published | `IQ4_XS` | paired against published |
|---|---|---|---|---|
| HumanEval (164) | 88.4% [83.5, 92.7] | 83.5% | 86.0% | gained 12, lost 4, exact McNemar p 0.077 |
| GSM8K (200, 512-token cap) | 89.5% [85.0, 93.5] | 83.0% | 88.5% | gained 19, lost 6, exact McNemar p 0.015 |

Reference-answer NLL per token (code and math text, not WikiText): HumanEval 0.4585 against 0.4729 (ratio 0.970),
GSM8K 0.8774 against 0.9044 (ratio 0.970). Truncated answers: HumanEval 1.8% against 1.2%, GSM8K 8.5% against 12.5%.
Median decode speed 37.5 and 36.7 tok/s against 37.1 and 37.0 (machine load not recorded; not a speed benchmark).

GSM8K and the token cap (derived from the rows): 12 of the 19 gained items were truncated at 512 tokens in the
published run, so part of the gain is reaching an answer before the cap. On the 168 items truncated in neither run
the GPTQ build gains 7 and loses 0 (97.6% against 93.5%).

## Verdict against the plan

- Upper bound: `bf16attn / shipped` 0.9236, well below 0.99, so attention explains a large part of the gap.
- Primary: **PASS**. Full-split ratio 0.9402, upper 95% bound 0.9425, below the 0.99 bar.
- Tasks: no regression; both suites gained more items than they lost (GSM8K significant at p 0.015, HumanEval not,
  p 0.077).
- Calibration caveat: the calibration set holds WikiText-2 train and Python stdlib text, so WikiText-2 and HumanEval
  are near the calibration domain and GSM8K is not. On GSM8K reference answers the NLL per token improves about 3%,
  where full-split WikiText-2 perplexity improves about 6% (log-PPL drop 0.062). So WikiText-2 flatters GPTQ, roughly
  by half; the gain off the calibration domain is real but smaller.
- Size and integrity: as planned.

## What this does not show

- The GPTQ build still trails llama.cpp `IQ4_XS` and `Q4_K_M` on full-split perplexity (+2.9% and +2.4%, paired
  intervals exclude zero). On tasks it is level with `IQ4_XS`: on the paired items (derived from the stored rows)
  HumanEval 11 more right and 7 more wrong (exact McNemar p 0.48), GSM8K 8 and 6 (p 0.79). `IQ4_XS` was run through
  llama-server, not the same runner. Against BF16 the paired full-split ratio is 1.0393 [1.0376, 1.0411] (derived).
- Run on one Mac only. Not yet run on the CUDA runner (Windows, WSL2), which reads the same file.
- The build needs HS-OS v3 code (unpublished, read-only under `HSOS3/`), like the 27B v2 build.
- Not measured: MMLU-Pro and Global-MMLU, long context, thinking on.
- The published file, its cartridges and its fingerprint are unchanged. A cartridge trained for `f566de22...` will not
  load on this file, which has its own fingerprint; it needs its own identity cartridge if released.
