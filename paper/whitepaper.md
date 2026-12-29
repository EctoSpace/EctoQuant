# EctoQuant: a verifiable rotated-4-bit model format, a native Metal runner, and Butterfly skill cartridges for local LLMs

Version of 2026-12-04. Every number in this paper is measured on one Apple M4 Pro (20-core GPU, 48 GB) unless it is marked
**projected**.

## Abstract

EctoQuant packages a rotation-quantized 27B hybrid model (Qwen3.8-27B: 48 Gated DeltaNet and 16 full-attention layers)
as a single memory-mapped file (`.ecqf`, 13.12 GiB, 3.98 quantized body / 4.19 bits per weight whole-file). The file is
integrity-pinned end to end (tensor table, manifest, tensor region and tokenizer sidecars are all SHA-256 bound), and a
native Objective-C++ / Metal runner decodes it at 13.4 tokens/s with output identical, token for token, to an
independent MLX reference.
Small `.ecpl` "cartridges" of 2-stage Givens rotation angles (276,480 angles, about 330 KiB, butterfly-style) adapt the
model to a new skill inside the rotation the runner already performs. On the Metal runner for Qwen3.8-27B a loaded
cartridge adds no measured decode time; on the CUDA runner for Qwen3.5-9B one cartridge costs about 5% decode speed
(two cost 8%, eight cost 30%).

The paper reports results against fair baselines, including ones that beat EctoQuant. On the full WikiText-2 test split
(289,618 predictions) the format's quality (PPL 8.830) trails a same-size llama.cpp UD-IQ4_XS GGUF (8.494) and stock
MLX 4-bit (8.648); decode speed is 0.95x and 0.86x theirs. The paper then measures four routes to close the gap without
changing the file layout or the kernels: calibrated (GPTQ) attention quantization (applied model-wide in a v2 file of
identical size: PPL 8.830 to 8.641, tying MLX 4-bit with a 7% smaller file, still behind IQ4_XS), the checkpoint's own multi-token-prediction head (built: 1.44x to 1.50x faster decoding, 19.19 and 19.74
tokens/s against 13.3 plain, with output bitwise identical to plain decoding), lossless entropy coding of the stored codes (floor: 7.8% smaller), and rotation healing (does not work). On a skill the
base model cannot do at all (translating Python into an invented language), a 2-stage Givens cartridge learns the skill
without non-finite loss (though over-rotation still degrades general text silently without a drift check), but with
the same KL anchor against forgetting a rank-1 LoRA adapter of similar size learns more and forgets less (single seed
each; section 6), and simply putting the language manual in the prompt beats both (40/40 vs 26/40 on the first 40
test programs), at 14 times the prompt length.

## 1. Format

Specification: `spec/FORMAT_SPEC.md`. Summary:
- **Weights.** Every linear is stored as `W ~ Q(W R)`: the input dimension is rotated by Rademacher signs, a blockwise
  Hadamard transform (block 1024) and a 2-stage Givens plate (butterfly-style, strides 64 and 1), then quantized in
  groups of 128 with fp16 scale and zero. Because the plate has 2 stages rather than `log2(n)` stages, each coordinate
  mixes with 3 others only (4-dimensional blocks, 4 angles each), which makes it closer in expressivity to RoAd or
  GOFT than to a full BOFT butterfly factorization. Author's earlier HS-OS v3 converter recipe (converter source
  unreleased): MLP projections 4-bit rotated GPTQ; attention and DeltaNet projections 3-bit round-to-nearest with clip
  search (4-bit for v_proj, layer 0 and layers 62-63); embeddings int8; lm_head 4-bit. Note that GPTQ calibration and
  later KL anchors use WikiText-2 train while perplexity and forgetting are scored on WikiText-2 test, which favours
  EctoQuant on WikiText relative to GGUF builds calibrated on other corpora and makes WikiText forgetting a best case
  (Python forgetting is roughly twice as large in section 6).
- **Integrity.** A 128-byte header carries the SHA-256 of the canonical tensor table (the model's fingerprint) and of
  the manifest (in v1 the table holds layout only; see 4.1.1 for why v2 adds per-tensor content hashes). The manifest pins the SHA-256 of the tensor region and of every tokenizer and chat-template sidecar;
  every runner refuses to load on any mismatch (`python/tests/test_sidecars.py` tampers each file and checks the
  refusal).
- **Zero-copy loading.** Tensors are 128-byte aligned at fixed offsets so the runner maps the file once and hands
  page-aligned windows to Metal without copying (`newBufferWithBytesNoCopy`).
- **Cartridges (`.ecpl`).** int8 Butterfly angles per plated module, bound to the base fingerprint, with CRC-32 and
  SHA-256 of the payload and optional detached Reed-Solomon parity. A loader refuses a cartridge for a different base.

## 2. Runner

`native/`: Objective-C++ engine with Metal kernels, exposed as a C library (`libectoquant.dylib`) and a CLI.
For decode, a small kernel rotates the input vector (signs, Hadamard, Butterfly plate) and a dequantize-matvec kernel
reads the rotated weights; the two are separate dispatches in one command buffer. GEMM kernels for prefill, Gated DeltaNet recurrent state and causal
convolution on the GPU, KV cache for the 16 attention layers, native BPE tokenizer.

| check | result | source |
|---|---|---|
| native vs MLX reference, 256 greedy tokens | identical | `reports/m3_report.md` |
| native vs reference, top-10 logits, 885-token prompt | top-1 agrees at 885/885 positions, max diff 2.8e-3 (exact path) | `python/tests/m3_compare.py` |
| repeated runs | identical | `reports/m3_report.md` |
| `--fast-prefill` (half-precision prefill) vs exact | identical 256 generated tokens; top-1 885/885; PPL 8.0157 vs 8.0154 (upstream slice) | `reports/m3_report.md` |
| per-window NLL, native vs cached MLX path | within 6e-7 relative | `experiments/dsl_cartridge` |
| `release/verify_install.sh` (fresh clone, build, deep integrity, format tests, sidecar pins, determinism) | all pass for v1 and v2 | run log, not stored in the repository |

**Host programs.** The library is driven by two hosts: the C CLI and a Python ctypes script. Same prompt, 128 tokens,
3 repeats with cooldown (`experiments/hosts/results/host_bench.json`):

| host | decode tok/s (median) | first token | max resident memory (model file is mapped, not counted) |
|---|---|---|---|
| C CLI | 13.68 | 0.419 s | 0.33 GiB |
| Python ctypes | 14.01 | 0.420 s | 0.35 GiB |

Both print identical output. The difference is within run-to-run noise: the GPU work is the same library call, so
the host language does not set decode speed.

## 3. Fair comparison (Steps 1 and 2)

Protocol: `reports/step1_2_report.md`. Cooled sessions (60 s idle before every run), rotating order, paired rounds,
same prompts and token ids for every runner; perplexity on all 567 windows of the WikiText-2 test split with a paired
bootstrap.

| runner | weights GiB | decode tok/s | paired native speedup | unified memory GiB | PPL (full split) |
|---|---|---|---|---|---|
| EctoQuant native | 13.12 | 13.3 to 13.9 | | 14.16 | 8.830 |
| llama.cpp UD-IQ4_XS | 13.37 | 13.89 | x0.954 | 13.96 | 8.494 |
| llama.cpp UD-Q4_K_XL | 16.45 | 12.52 | x1.119 | 17.04 | 8.407 |
| mlx-lm 4-bit | 14.09 | 15.80 | x0.858 | 15.02 | 8.648 |

EctoQuant is not on the size / speed / quality Pareto front: the same-size IQ4_XS dominates it. The rest of this paper
is about what can and cannot close that gap.

## 4. Where the quality goes, and what recovers it

### 4.1 Requantization gate (layers 54-63)

`experiments/requant/`. The ten last layers are requantized from the original BF16 weights with the upstream code and
scored on 64 WikiText-2 test windows and 24 Python standard-library windows, paired against the shipped file.
Calibration: 64 WikiText-2 train and 32 Python sequences of 384 tokens, disjoint from every evaluation set.

| recipe (layers 54-63) | bytes | WikiText PPL change [95% CI] | Python PPL change [95% CI] |
|---|---|---|---|
| upstream recipe re-run (1.774 GiB) | same | +0.04% [-0.17, +0.27] | +0.23% [-0.29, +0.72] |
| attention GPTQ instead of RTN | same | -0.40% [-0.67, -0.13] | -0.54% [-1.31, +0.17] |
| BF16 (no quantization, bound) | 4x | -1.39% [-1.62, -1.15] | -2.00% [-2.87, -1.18] |
| 3-bit gate/up (+ attention GPTQ) | -11.7% | +0.83% [+0.40, +1.25] | +1.35% |
| 4-bit attention, 3-bit gate/up | -5.8% | +0.58% [+0.16, +1.01] | +0.67% |
| all MLP 3-bit (+ attention GPTQ) | -17.5% | +1.97% [+1.46, +2.51] | +1.90% |

The re-run reproduces the shipped tensors, so the gate is faithful. Calibrated attention recovers about 29% of these
layers' quantization loss for free.

### 4.1.1 Model-wide: the v2 file

`experiments/requant/build_v2.py` applies the winning recipe to the whole model: all 208 attention and DeltaNet
projection modules that upstream quantized with round-to-nearest are re-quantized with GPTQ (same bits, same group
size, same rotation seeds), every MLP tensor is copied from the shipped file, and calibration activations are
propagated layer by layer through the BF16 model while the 18 original shards are downloaded and deleted one at a time
(only the shard in use is kept on disk, apart from five shards cached for other experiments). The file layout, offsets and tensor count are identical to v1 (`build_v2.py
selftest` rewrites v1 byte-for-byte from its own tensors), so the runner needs no change. Build time 76 min.

| file | bytes | PPL, full WikiText-2 test split | paired ratio to v1 [95% CI] |
|---|---|---|---|
| v1 (shipped recipe) | 13.12 GiB | 8.8297 | |
| v2 (attention GPTQ) | 13.12 GiB | 8.6407 | 0.9786 [0.9767, 0.9805] |
| mlx-lm 4-bit | 14.09 GiB | 8.6477 | 0.9794 [0.9770, 0.9818] |
| llama.cpp UD-IQ4_XS | 13.37 GiB | 8.4939 | 0.9620 [0.9598, 0.9642] |

v2 removes 2.1% of perplexity at zero size and zero speed cost, which closes about 56% of the gap to UD-IQ4_XS and
ties stock MLX 4-bit with a 7% smaller file. It does not reach IQ4_XS: the remaining gap sits in the MLP (upstream's
4-bit rotated GPTQ) and in the 3-bit attention and DeltaNet projections.

**A format weakness this exposed.** The v1 fingerprint is the SHA-256 of the canonical tensor table, which lists
names, dtypes, shapes, offsets and sizes but not contents. A same-shape requantization therefore keeps the same
fingerprint, and a v1 cartridge would load into v2 without complaint even though the weights under it changed. The v2
writer adds a `sha256` of each tensor's bytes to its table entry, so the fingerprint now binds to the weights; readers
ignore unknown keys, so this is backward compatible. Proposed for spec v1.1: make the per-tensor hash mandatory.
Checked: the native runner loads the v1 identity cartridge on v1 and refuses it on the content-fingerprinted v2 (`ECPL base fingerprint does not match the loaded model`); v2 answers a short coding prompt correctly (`experiments/requant/results/v2_generate.json`).

### 4.2 Rotation healing (negative result)

Idea: train only the existing Butterfly plates (455,680 angles) of the ten requantized all-3-bit-MLP layers against the
BF16 teacher's top-64 distribution on the calibration set (`experiments/requant/heal.py`). The plates already exist in
the format, so a healed model would cost nothing at runtime.

| setting | held-out KL to teacher (8 code sequences) | WikiText PPL | Python PPL |
|---|---|---|---|
| all-MLP 3-bit, not healed | 0.0543 | 9.3146 | 2.5459 |
| healed, lr 1e-3, 2 epochs | 0.0697 | 9.7276 | 2.4716 |
| healed, lr 1e-4, 1 epoch | 0.0511 | 9.5619 | 2.5513 |

Healing does not recover the 3-bit loss; on WikiText it makes it worse at both learning rates. A rotation keeps norms
and cannot fix per-group scale and rounding errors; moving the plate away from zero also misaligns the input from the
basis the weights were quantized in. Related work that learns butterfly rotations (ButterflyQuant) learns them before
quantizing, not after.

### 4.3 Lossless entropy coding

`experiments/lossless/code_entropy.py` (256 sampled rows of each of 401 rotated linears, 25.6 B weights):

| quantity | stored | empirical entropy |
|---|---|---|
| weight codes, bits per weight | 3.734 | 3.470 (order-0), 3.467 (previous-code context) |
| scales and zeros, bits per weight | 0.250 | 0.171 |
| whole file | 13.12 GiB | 12.10 GiB floor |

Rotation makes the codes close to uniform, so a bit-exact entropy coder can save at most 7.8%. Prior work already
entropy-codes quantized or BF16 weights with GPU decoding (EntroLLM, DFloat11, EntQuant, ANS-in-GEMM work), so this is
not a new method, and on a bandwidth-bound decoder it only pays if decoding is fused into the matvec.

## 5. Speed: the checkpoint's own draft head

The released checkpoint contains a one-layer multi-token-prediction (MTP) head (425 M parameters) that the HS-OS
converter, mlx-lm 0.32.2 and transformers all drop. `experiments/mtp/build_mtp_head.py` quantizes it into the same
rotated 4-bit qlinear format (round to nearest, groups of 128) as a 215 MiB sidecar file that is bound to one main
file by its fingerprint; the runner refuses a head built for a different model. With `--mtp`, the native runner
decodes speculatively:

1. the head drafts the token after next from the main model's last hidden state and the embedding of the next token
   (input `concat[norm(embedding of token t+1), norm(norm(hidden at t))]`, one gated attention layer with its own KV
   cache, the main model's output head);
2. the main model scores [next token, draft] in one pass over the weights, with a 2-row variant of the decode matvec;
3. if its own greedy choice equals the draft, both tokens are kept (two tokens for one weight pass); otherwise the
   draft row is undone (the DeltaNet recurrent and convolution states are restored from a snapshot taken before it,
   the attention KV entry is overwritten later).

**Identical output by construction.** For every row, the 2-row kernels perform the same sequence of float operations
as the one-token decode kernels, and the DeltaNet and convolution steps run row by row with the decode kernels.
Every emitted token is therefore the main model's own argmax computed bit for bit as in plain decoding. The draft
only decides how many tokens one step produces.

**Kernel cost.** A first version that held both rows' inputs in registers made a verify step cost 1.6x a decode step
(fewer threads in flight, so less memory latency hidden). Holding fewer values per thread (3-bit: inputs streamed from
cache, 2 rows per simdgroup; 4-bit: weight words preloaded, 4 rows per simdgroup) brought it to 1.2x
(`experiments/mtp/results/verify_step_bench.txt`; on a quiet machine the 3-bit matvecs cost the same for 2 rows as
for 1, 18.5 vs 18.7 ms, and the 4-bit ones 54.5 vs 42.3 ms).

**Measured** (`experiments/mtp/spec_bench.py`; 256 new tokens per prompt, greedy, 2 repeats per prompt with the arm
order alternated and a 20 s cooldown before every run, a fresh process per run):

| suite | prompts | plain decode tok/s (median) | with `--mtp` | paired speed-up, median (range) | draft acceptance | identical output |
|---|---|---|---|---|---|---|
| everyday prompts, v2 file | 11 | 13.33 | **19.19** | **1.44x** (1.25 to 1.58) | 85.4% | 11/11 |
| Butterfly cartridge active in both arms, v1 file | 13 | 13.26 | **19.74** | **1.50x** (1.25 to 1.57) | 89.4% | 13/13 |

"Identical output" means the generated token ids are the same as plain decoding and the top-10 (token, logit) list
of every step is bitwise identical. The cartridge suite (10 Toyl translations from the test and OOD splits plus 3
everyday prompts) shows that this holds with an `.ecpl` cartridge loaded. Acceptance ranges from 71% (a translation
into German) to 98% (Python code). First-token time stays about the same (median 0.444 s plain, 0.454 s with
`--mtp` on the everyday prompts): the head adds a pass over the prompt. Plain decoding on this branch is also bitwise
identical to the runner before the change, so the default path is unchanged.

For comparison, the Step 1 sessions (2026-12-02, same machine and cooldown protocol, not re-run here because those
baseline files were not retained) measured plain mlx-lm 4-bit at 15.80 tok/s and plain llama.cpp UD-IQ4_XS at
13.89 tok/s. Plain native decode in this measurement (13.33) matches the native numbers of those sessions. This is a 1.44x to 1.50x
speed-up over EctoQuant's own plain mode at output identical to plain decoding, not a claim to be the fastest runner:
quality is unchanged (IQ4_XS still has the better perplexity), and both llama.cpp and MLX (MTPLX) also support
speculative decoding with draft heads and report larger speed-ups on their own setups; neither was measured in
speculative mode on this Mac.

**Measurement note.** A Python script, `experiments/mtp/mtp_accept.py`, gave 77.7% acceptance by running the head
teacher-forced in Python. That script started the head's cache at position 1, so its causal mask let each position
see the next head row, which contains the embedding of the token being predicted. The native runner masks
correctly; its measured acceptance during real decoding is the 85.4% and 89.4% above.

## 6. Skill cartridges vs LoRA (Step 3)

`experiments/dsl_cartridge/`. Task: translate random Python functions into Toyl, a language invented for this test
(generator and interpreter in `toyl.py`), so no pretraining data can contain it. 300 train, 40 dev, 120 test, and 80
out-of-distribution programs (longer, deeper, with a construct never seen in training). Score: exact match of the
greedy translation. Forgetting: paired perplexity change on WikiText-2 and Python source. The base model scores 0 on
every split.

All runs: 300 training programs, one epoch schedule, scored with the MLX reference path. "KL" is the weight of a
penalty that keeps the adapted model's next-token distribution close to the base model's on general text. Brackets
are paired bootstrap 95% intervals. Ranges are min to max over seeds 0, 1, 2.

| arm | params | lr | KL | seeds | test | OOD | WikiText PPL change | Python PPL change |
|---|---|---|---|---|---|---|---|---|
| Butterfly cartridge (MLP, layers 54-63) | 276,480 | 3e-4 | 0 | 1 | 23/120 | 2/80 | +1.6% | +2.5% |
| Butterfly cartridge | 276,480 | 1e-3 | 0 | 3 | 73 to 80 | 24 to 27 | +3.8 to +4.0% | +6.1 to +6.3% |
| Butterfly cartridge | 276,480 | 3e-3 | 0 | 1 | 94/120 | 33/80 | +11.3% | +15.1% |
| Butterfly cartridge | 276,480 | 1e-2 | 0 | 1 | 91/120 | 32/80 | +67.5% | +58.7% |
| Butterfly cartridge | 276,480 | 1e-3 | 1 | 1 | 60/120 | 20/80 | +1.3% [+1.1, +1.5] | +2.5% [+1.7, +3.1] |
| Butterfly cartridge | 276,480 | 1e-3 | 4 | 1 | 26/120 | 5/80 | +1.0% | +0.7% |
| LoRA rank 1 (MLP, layers 60-63) | 270,336 | 1e-3 | 0 | 3 | 62 to 74 | 19 to 24 | +6.1 to +10.7% | +22.1 to +32.7% |
| LoRA rank 1 (layers 60-63) | 270,336 | 1e-3 | 1 | 1 | 20/120 | 7/80 | +2.5% | +2.2% |
| LoRA rank 1 (layers 60-63) | 270,336 | 3e-3 and 1e-2 | 0 | 1 | diverged | | | |
| LoRA rank 1 spread (MLP, layers 54-63) | 225,280 | 3e-4 | 0 | 1 | 75/120 | 25/80 | +6.0% | +17.5% |
| LoRA rank 1 spread | 225,280 | 1e-3 | 0 | 3 | 81 to 98 | 26 to 35 | +14.7 to +24.1% | +52.7 to +73.2% |
| LoRA rank 1 spread | 225,280 | 1e-3 | 1 | 1 | **81/120** | **31/80** | +1.2% [+1.0, +1.5] | **+0.4% [-0.2, +1.0]** |
| LoRA rank 4 (layers 60-63) | 2,703,360 | 3e-4 | 0 | 1 | 102/120 | 32/80 | +10.6% | +28.8% |
| LoRA rank 4 | 2,703,360 | 1e-3 and 3e-3 | 0 | 1 | diverged | | | |

What this shows:

- **Without the KL penalty** the cartridge forgets far less than LoRA at similar skill (spread LoRA at 1e-3 forgets
  4 to 6 times more on WikiText and about 10 times more on Python). The cartridge loss never went non-finite at any
  learning rate tried, while LoRA diverged at 3e-3 (rank 1) and 1e-3 (rank 4). However, staying finite does not prevent
  silent quality collapse: at lr 1e-2 WikiText perplexity jumped +67.5% without any training error, so every run still
  needs a drift check.
- **With the KL penalty** the advantage is gone: spread rank-1 LoRA learns more (81 vs 60 test, 31 vs 20 OOD) and
  forgets less (+0.4% vs +2.5% on Python). One seed per KL point.
- **What the cartridge still offers** is engineering, not accuracy: on the Metal runner for Qwen3.8-27B it adds no
  measured decode time (on the CUDA runner for Qwen3.5-9B one cartridge costs about 5% decode speed, and each stacked
  cartridge adds more), and the file is bound by fingerprint to the exact base weights it was trained for. Every run
  still requires a drift check and a sensible step budget rather than blind training.

**Native runner and in-context control** (first 40 programs of test and OOD, greedy, the native Metal runner; exact
match and "runs and gives the same output"):

| | test exact | test runs | OOD exact | OOD runs | mean prompt tokens (test) | median seconds per program (test / OOD) |
|---|---|---|---|---|---|---|
| Butterfly cartridge, lr 1e-3, seed 0 | 26/40 | 29/40 | 10/40 | 13/40 | 103 | 8.9 / 32.6 |
| no cartridge, language manual in the prompt | **40/40** | **40/40** | **29/40** | **32/40** | 1,422 | 32.4 / 62.1 |

The native runner gives the same exact-match verdict as the MLX reference path on all 80 of these programs (26 and 10
in both), so the cartridge works unchanged in the shipped runner. But **putting the language rules in the prompt is far more accurate** than any adapter tested here,
at 14 times the prompt length and 2 to 4 times the time per program. Adapters (cartridge or LoRA) are worth it only
when the manual does not fit the context, or when prompt length and latency matter more than accuracy.

Prior art: BOFT reports that orthogonal butterfly fine-tuning forgets less than LoRA; the EctoQuant-specific parts are
the zero-runtime-cost fusion into the quantizer's rotation and the fingerprint binding.

**Trainer for users.** `trainer/train_cartridge.py` turns any JSONL file of `{"prompt", "completion"}` pairs into a
cartridge for the shipped file. Smoke test on the 60-example sample (`trainer/examples/toyl_sample.jsonl`, 3 steps):
448 s end to end on the M4 Pro, of which 118 s training and the rest caching layer 0-53 activations; held-out token
accuracy 0.807 to 0.842 (exact match 0/6 to 0/6, as expected after 3 steps); the 30-plate cartridge loads in the
native runner and decodes at 13.4 tok/s.

**Audio: the same plate on a music model** (experiment, not part of the `.ecqf` format; full report in
`reports/audio_cartridge.md`, numbers in `experiments/audio_cartridge/results/summary.json`). The section 6 plate
(strides 64 and 1, angles only) was put in front of the 192 attention linears of ACE-Step 1.5 turbo (2B parameter DiT,
bf16, frozen) and trained on 64 house-music clips against a rank-64 LoRA on the same layers, with identical clips,
captions, 1,600 steps, data order, timesteps and noise. One RTX 5080, one seed, two held-out clips of the same style.

| | params | file | lr | s/step | peak VRAM | eval loss, train clips | eval loss, held-out |
|---|---|---|---|---|---|---|---|
| LoRA r64 | 44,040,192 | 84.05 MiB | 1e-4 | 3.30 | 4.96 GiB | 1.368 to 0.750 | 1.424 to 0.810 |
| Butterfly plate | 393,216 | 1.52 MiB | 1e-2 | 4.24 | 4.68 GiB | 1.368 to 0.759 | 1.424 to 0.826 |

The plate gets within 1.2% (train) and 2.0% (held-out) of LoRA's loss with 112 times fewer parameters. It needs a
learning rate 100 times higher (picked from 1e-3, 3e-3, 1e-2 on held-out loss; LoRA used its untuned default), and
both arms reached about 96% of their final loss drop by epoch 25 of 100. Unlike in the `.ecqf` runner, the plate is not
free here: ACE-Step's weights are not rotated, so it is an extra step (generation +39% against the base, about the
same as an unmerged LoRA, +33%).

How it sounds runs against the loss. In a first listening test (one listener, not blind, 10 tracks per arm from the
same prompts and seeds) the plate's tracks sounded better: balanced across lows, mids and highs, where the LoRA
sounded overpowered. A spectral measurement fixed in advance agrees in direction. Medians of band energy share were:

| band | base | LoRA r64 | plate | training clips |
|---|---|---|---|---|
| below 250 Hz | 86.8% | 67.5% | 78.2% | 73.5% |
| 250 Hz to 4 kHz | 9.3% | 30.9% | 19.0% | 19.8% |

By arm medians, the LoRA overshoots the training clips' mid share and the plate lands on it. Paired by prompt and
seed, the gap is smaller: +4.7 points of mids for the LoRA, in 7 of 10 pairs. The comparison with the clips was made
after the numbers were in. It also reverses on brightness, where both arms are darker than the clips and the LoRA is
closer to them. The LoRA is brighter than the plate:
its spectral centroid is higher in 8 of 10 paired tracks, at +94 Hz median. Peak and RMS levels rule out loudness as
the cause: every file peaks at -1.0 dBFS, and the LoRA's RMS is 0.6 dB lower. This compares one LoRA setting (rank
64, full strength, default rate) with one plate setting, not the methods in general. One hypothesis is that a pure
rotation cannot scale any direction up, which makes overshooting harder; that is untested.

Not measured: a blind test, forgetting outside the style, and a LoRA of the same size. The text result above (a
same-size LoRA wins once forgetting is guarded) says the last one matters.

## 7. Vision

The checkpoint is a vision-language model; the format so far keeps only the text weights. The original vision encoder
(461 M parameters) runs in the reference path and feeds the EctoQuant text model (3-axis interleaved rotary positions):

| test image (synthetic) | answer | with image | without image |
|---|---|---|---|
| red circle | shape and color | PASS | "Red circle" (guessable) |
| text "QX-4271" | read the text | FAIL ("QX41") | "10. 100" |
| five squares | count | PASS ("5") | "0" |
| green triangle | shape and color | PASS | "Red circle" |
| bar chart | tallest bar | PASS ("C") | "C" (guessable) |

4 of 5 pass; two controls show the answer cannot be guessed without the image. A native port is not built.

## 8. Limitations

- One machine, one model. Three seeds for the main Step 3 points, one seed for the KL-anchored and learning-rate points.
- The Step 3 task is one synthetic language; real-task adapter benchmarks are not run yet.
- Requantization and healing are measured on 10 of 64 layers.
- The MTP speed-up is measured on 24 prompts of up to 256 new tokens; longer outputs and other prompt types may
  accept fewer drafts. The baselines it is compared with were measured on 2026-12-02.
- The vision path is the Python reference, not the native runner.
- The audio experiment (section 6) is one seed on one private dataset. Its listening result is one unblinded
  listener, backed only in direction by a spectral measurement. There is no blind test, no forgetting measure and no
  same-size LoRA yet, and it ran in PyTorch only.

### Prior work

Almost every technique in EctoQuant was published by others first. The table below attributes each component:

| Piece of EctoQuant | Prior work | What EctoQuant adds |
|---|---|---|
| Random signs + randomized Hadamard before rounding | QuIP, QuIP#, QuaRot | Packaged with per-tensor integrity hashes in `.ecqf` and native runners. |
| Second-order rounding (GPTQ) | Frantar et al. 2022 (GPTQ) | Applied to rotated attention and MLP weights in the shipped files. |
| Rotation on the input at inference, fused kernel, groups of 128 | ParoQuant, ButterflyQuant, SpinQuant | Metal and CUDA runners verified token-for-token against independent references. |
| Input-side orthogonal / Givens-pair adapters on quantized or full-precision models | OFT, BOFT, GOFT, RoAd, OFTv2 and QOFT | A 2-stage Givens plate (butterfly-style, 4-way blocks) sharing the quantizer's activation rotation slot, bound by weight-byte fingerprint to one exact base file. |
| Multi-token prediction (MTP) speculative draft head | DeepSeek-V3; llama.cpp and MTPLX implementations | Bitwise-identical greedy output checked per prompt against plain decoding on Qwen3.8-27B. |
| Verifiable single-file model packaging | GGUF, safetensors, OpenSSF model signing (Sigstore) | Per-tensor SHA-256 content hashes and pinned sidecars checked before inference (complements publisher signing; no signature yet). |

Note on naming: a full butterfly factorization (BOFT, ButterflyQuant) uses `log2(n)` stages. The `.ecpl` plate has
2 stages (strides 64 and 1), so each coordinate mixes with 3 others only (4-dimensional blocks, 4 angles each). In
expressivity it is closer to RoAd or GOFT than to full BOFT.

## References

- QuIP / QuIP#: Chee et al., QuIP: 2-Bit Quantization of Large Language Models With Guarantees (2023); Tseng et al., QuIP#: Even Better LLM Quantization with Hadamard Incoherence and Lattice Codebooks, arXiv 2402.04396.
- GPTQ: Frantar et al., GPTQ: Accurate Post-Training Quantization for Generative Pre-trained Transformers, arXiv 2210.17323.
- QuaRot: Ashkboos et al., QuaRot: Outlier-Free 4-Bit Inference in Rotated LLMs, arXiv 2404.00456.
- SpinQuant: Liu et al., SpinQuant: LLM Quantization with Learned Rotations, arXiv 2405.16406.
- ParoQuant: Pairwise Rotation Quantization with Input-Side Activation Rotations, arXiv 2511.10645.
- ButterflyQuant: Learnable Orthogonal Butterfly Transforms, arXiv 2509.09679.
- OFT / BOFT: Qiu et al., Controlling Text-to-Image Diffusion by Orthogonal Finetuning (2023); Liu et al., Parameter-Efficient Orthogonal Finetuning via Butterfly Factorization, arXiv 2311.06243.
- GOFT: Ma et al., Parameter-Efficient Fine-Tuning with Givens Orthogonal Transformations, ICML 2024 (PMLR 235).
- RoAd: Liao et al., RoAd: 2D Rotation Adaptation for Parameter-Efficient Fine-Tuning, arXiv 2409.00119.
- OFTv2 / QOFT: Orthogonal Finetuning v2 and Quantized OFT (input-centric orthogonal adapters for quantized base models), EMNLP 2025.
- QTIP / EXL3: Tseng et al., QTIP: Quantization with Trellises and Incoherence Processing, arXiv 2406.11235.
- DFloat11: 70% Size, 100% Accuracy, arXiv 2504.11651.
- EntroLLM: Entropy Encoded Weight Compression, arXiv 2505.02380.
- EntQuant / Float8@2bits, arXiv 2601.22787.
- Approaching Shannon Bound with Lossless LLM Weight Compression, arXiv 2606.15789.
