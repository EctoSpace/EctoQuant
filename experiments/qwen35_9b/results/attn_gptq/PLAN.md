# Qwen3.5-9B attention GPTQ: plan and pass/fail criteria (written before any GPTQ number)

Written 2026-12-19, before `quantize` ran. Script: `experiments/qwen35_9b/attn_gptq.py`.

## Question

The published 9B (`f566de22...`) is +10.5% perplexity against BF16 on the full WikiText-2 test split (10.750 vs
9.725), where llama.cpp `IQ4_XS` is +1.0% at nearly the same size. Its attention and DeltaNet linears are 3-bit
round-to-nearest (RTN). The 27B v2 replaced RTN with GPTQ at the same bits, which moved its full-split perplexity from
8.830 to 8.641 (ratio 0.979). Does the same change help the 9B, and by how much?

## Gates (must pass before any result is believed)

| Gate | Pass |
|---|---|
| roundtrip | our RTN on the BF16 weights reproduces the stored tensors of every attention module of layers 0, 1, 3, 30, 31 exactly (qweight words, scales, zeros, seed, block) |
| refcheck | MLX reference on the published file vs native per-window NLL, first 4 windows: relative difference < 1e-4 |
| selftest | identity write: fingerprint, tensor-region hash, data end and all data bytes equal to the published file |

## Measurements

1. **Subset, MLX reference, paired per window** (first 48 windows of the full split, 24,528 predictions):
   `shipped`, `gptq` (new codes, same quantized kernel), `bf16attn` (attention and DeltaNet linears dense BF16, the
   rest as shipped). `bf16attn / shipped` is the most any attention requantization at these bits could recover.
2. **Primary, full split, native Metal runner** (`benchmarks/wikitext_full_ppl.py`, same 289,618 predictions and
   `ids_sha256 97b57c6b...` as the published run): PPL ratio `gptq / shipped` with a paired bootstrap 95% interval
   over the 567 windows.
3. **Tasks** (`benchmarks/real_tasks.py`, the same HumanEval 164 and GSM8K 200 items and settings as
   `reports/qwen35_9b_eval/tasks_ecqf`): paired per item against the published file.

## Criteria

- Upper bound: if `bf16attn / shipped` on the subset is above 0.99, attention cannot explain most of the gap; say so.
- Primary PASS (worth a candidate v0.2 file): full-split ratio upper 95% bound below 0.99.
  MARGINAL: interval below 1.0 but upper bound at or above 0.99. FAIL: interval includes 1.0, or ratio above 1.
- Tasks: no regression, meaning neither suite loses more items than it gains beyond chance (paired counts and an
  exact McNemar p-value reported). At 164 and 200 items the tasks can show a regression, not a small gain.
- Caveat stated up front: the calibration set includes WikiText-2 *train* text, so WikiText-2 test perplexity can
  favour GPTQ more than other text; the tasks are the cross-check.
- Size and integrity: bits unchanged, so the file size stays within a few KiB of 5,017,177,344 bytes;
  `inspect_ecqf.py --deep` must pass; the new file gets a new fingerprint and never replaces the published one.

## Scope

A measured result in this folder first. A README, card, site or CHANGELOG claim follows only if the gates above pass.

## Addendum, before `quantize` ran: roundtrip gate

The roundtrip gate as written ("exactly") did not pass. All 17 modules have matching seeds and blocks; the stored code
words match in 99.99933% to 99.99999% of words; scale differences are at most 8.5e-4 and zero-point differences at most
3.0e-3, most at the fp16 step of 3.8e-6 to 7.6e-6 (`roundtrip.json`). The published 9B was built on an RTX 5080 with
torch 2.14.1+cu130 (`results/ppl.json`); this rerun is on the Mac CPU. The 27B roundtrip of the v2 build shows the same
pattern (word match 0.9999986 to 1.0, scale differences up to 6.7e-4, `experiments/requant/results/roundtrip.json`) and
was accepted then. Reading: the key mapping, rotations and algorithm match; the differences are float rounding between
devices flipping rare ties. Decision: continue, and treat this as the device noise floor. The `shipped` arm keeps the
file's own RTN codes, so any GPTQ gain is measured against the real published file.
