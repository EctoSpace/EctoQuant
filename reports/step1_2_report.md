# Steps 1 and 2: fair baselines and the full WikiText-2 test split

Date: 2026-12-02. Machine: Apple M4 Pro, 48 GiB unified memory, macOS 27.2.1. Model: Qwen3.8-27B.
Generated tables with every run: `reports/fair_baselines.md`; raw data: `reports/fair_baselines/`.

## Verdict

1. **EctoQuant is not on the size / speed / quality Pareto front.** The same-size llama.cpp UD-IQ4_XS GGUF dominates
   it:
   - **Size:** the same within 2%.
   - **Decode speed:** at least as fast. Native ran at x0.954 in its own session, slower in 9 of 9 rounds.
   - **Quality:** 3.8% lower perplexity.

   This verdict rests on the 3% size tie band. Strictly, the `.ecqf` is 0.25 GiB (1.9%) smaller, and by that edge alone
   EctoQuant would stay on the front.
2. **Quality: every baseline beats EctoQuant.** On the full WikiText-2 test split (289,618 predictions), EctoQuant's
   PPL is 8.830. IQ4_XS scores 8.494 (3.8% lower), stock MLX 4-bit 8.648 (2.1% lower) and the larger Q4_K_XL 8.407
   (4.8% lower). All gaps are far outside the 95% paired bootstrap intervals.
3. **Decode speed:**
   - EctoQuant beats only the larger Q4_K_XL, by 1.12x.
   - It reaches 0.95x of IQ4_XS's speed (slower in 9 of 9 rounds) and 0.86x of MLX 4-bit's (slower in 9 of 9).
   - **First token:** with `--fast-prefill` it is about level with llama.cpp and ahead of MLX. The clocks differ by
     runner; see Caveats.
4. **Where EctoQuant still wins:**
   - **Size:** 7% smaller than MLX 4-bit and 20% smaller than Q4_K_XL.
   - **Sustained load:** it may lose less speed than llama.cpp under long back-to-back load. That is an untested
     observation; see "Sustained load" below.

## What was measured

| baseline | source | weights GiB | why |
|---|---|---|---|
| EctoQuant `.ecqf` | `models/qwen3.8-27b.ecqf` | 13.12 | the format under test |
| UD-IQ4_XS GGUF | unsloth/Qwen3.8-27B-GGUF | 13.37 | same-size llama.cpp baseline (see note) |
| UD-Q4_K_XL GGUF | already on disk | 16.45 | the M3 baseline, as a control |
| MLX 4-bit (g64, affine) | mlx-community/Qwen3.8-27B-4bit | 14.09 | stock mlx-lm 0.32.2 |

- **Q3_K_M substitution.** No plain Q3_K_M exists for this checkpoint in the unsloth repo. UD-IQ4_XS (1.9% larger than
  the `.ecqf`) is the closest size. UD-Q3_K_XL (12.24 GiB) was not measured.
- **MLX size.** The MLX safetensors also hold the vision tower, which mlx-lm drops at load. The size counts only the
  text tensors it loads (14.09 of 14.96 GiB on disk).
- **Disk.** Baselines were downloaded one at a time to `models/baselines/` (gitignored), checking free space before
  each download, and deleted after use. IQ4_XS was downloaded twice, for the reason below. The second copy (the speed
  session) matched the published SHA-256 locally. The first copy (the PPL runs) had the same byte size and passed the
  download tool's own check, but was not hashed locally. Every downloaded file is now deleted; 78 GiB is free.
  `experiments/sct_probe/work/` was deleted first.

## Step 1: speed and memory

### Method, and why the first sessions were redone

A session interleaves native, native `--fast-prefill` and one baseline over 3 prompts x 3 repeats (256 greedy new
tokens), in a rotating order, with one model loaded at a time. Each baseline is judged against the native runs of its
own session, round by round.

The first sessions ran back to back with no idle time and gave native a 1.13x lead over IQ4_XS. A control session
(native and Q4_K_XL only) explained it. After about 20 minutes of continuous GPU load, this machine slows down, and
llama.cpp slows more than native. This is consistent with throttling, but `pmset` recorded no thermal warning, so the
mechanism is not verified. Q4_K_XL fell from 12.1 to 10.3 tok/s, native only from 13.9 to 13.2. As a result the native /
Q4_K_XL ratio climbed from 1.15 to 1.29, against 1.11 in M3. Every one of those runs started with its weight file
fully resident, so page eviction was not the cause.

With 60 s of idle time before every run, all speeds stay flat and native / Q4_K_XL is back to 1.11 to 1.13, matching
M3. The results below are all from these cooled sessions. The first sessions are kept, labelled, in
`reports/fair_baselines/sessions_sustained/`.

### Results (cooled sessions)

| runner | weights GiB | decode tok/s median (min to max) | paired native speedup | GiB/s | unified memory GiB | PPL full split |
|---|---|---|---|---|---|---|
| EctoQuant native | 13.12 | 13.31 to 13.89 (session medians) | | 175 to 182 | 14.16 | 8.8297 |
| EctoQuant native `--fast-prefill` | 13.12 | 13.31 to 13.88 | | 175 to 182 | 14.17 | 8.8297 |
| UD-IQ4_XS GGUF (llama.cpp) | 13.37 | 13.89 (13.85 to 13.97) | x0.954 (0.951 to 0.964) | 186 | 13.96 | 8.4939 |
| UD-Q4_K_XL GGUF (llama.cpp) | 16.45 | 12.52 (12.29 to 12.54) | x1.119 (1.108 to 1.130) | 206 | 17.04 | 8.4069 |
| MLX 4-bit (mlx-lm) | 14.09 | 15.80 (15.11 to 15.92) | x0.858 (0.821 to 0.892) | 223 | 15.02 | 8.6477 |

- **Paired native speedup:** native tok/s divided by the baseline's tok/s in the same round (same prompt and repeat,
  run back to back), as the median (min to max) over 9 rounds (6 for Q4_K_XL). This number carries the verdict.
  Native's own session medians varied (13.31 to 13.89 tok/s), but within each round the order never flipped.
- **GiB/s:** tok/s x weights GiB, which removes the advantage a smaller file gets for free in memory-bound decode.
  Every baseline moves more effective GiB/s than native.
- **Prompt tokens:** identical across runners in every session (42, 36 and 32).
- **MLX session residency:** MLX holds its own 15 GiB copy of the weights plus its file cache, which pushed native's
  `.ecqf` partly out of memory before some native runs (25% resident at the lowest). In the rounds where native
  started fully resident, the ratio was still 0.83 to 0.89, so the MLX verdict does not depend on this.

| first token, seconds (prompt 0 / 1 / 2) | native | native `--fast-prefill` | IQ4_XS (llama.cpp) | MLX 4-bit |
|---|---|---|---|---|
| median per prompt | 0.76 / 0.74 / 0.44 | 0.52 / 0.47 / 0.39 | 0.54 / 0.54 / 0.31 | 0.78 / 0.75 / 0.51 |

The first-token clocks differ (see Caveats), so treat this as indicative. With `--fast-prefill`, native is ahead of
llama.cpp on two prompts and behind on the third, and ahead of MLX on all three.

### Unified memory metric

The same definition is used for every runner: **peak physical footprint** (`/usr/bin/time -l`) **plus the weight-file
pages resident in memory** (mincore), with the second part counted only when the runner maps its weights file.
- **Native and llama.cpp** map their weights, so the second part is counted. Native's figure (14.16 GiB) matches the
  engine's own report to the hundredth.
- **MLX** was decided from the measurement, not assumed. Its footprint (15.02 GiB) exceeds its weights, so it copies
  them; mlx-lm's own peak report (15.48 GB) agrees.
- **Max RSS** (the M3 metric for baselines) would have been wrong both ways: 0.33 GiB for native, which maps its
  weights for the GPU only, and 9.5 to 14.7 GiB for MLX.

### Sustained load (secondary result)

Without idle time, after about 20 minutes of continuous decoding, the order against llama.cpp flips:
- **IQ4_XS:** native led it 1.13x (1.06 to 1.20).
- **Q4_K_XL:** native led it 1.25x to 1.30x.
- **MLX:** stayed ahead (native at 0.86x).

This suggests native loses less speed under sustained load. Only the Q4_K_XL control recorded pre-run residency (100%
in every run). The IQ4_XS and MLX sessions did not, and they ran with higher background load (WindowServer at about
23% CPU, Spotlight indexing the new files). Treat this as an observation worth a dedicated test, not a verdict.

## Step 2: full WikiText-2 test split

- **Rows:** all 4,358 rows of `wikitext-2-raw-v1` test. Upstream's filter (drop rows under 40 characters) keeps 2,043,
  joined with blank lines.
- **Tokens:** 290,185 ids from the model's own tokenizer, scored in 567 independent 512-token windows (289,618
  predictions).
- **Continuity with M3:** the first 1,024 ids are byte-identical to the M3 v2 slice (checked by hash), and native's
  first two windows reproduce the M3 NLL bit for bit (2127.1510051068267).
- **Native runs in one process:** native was driven through `libectoquant.dylib`. Each `ecq_score_ids` call resets all
  state, so this is the same math as `ectoquant score`.
- **Tokenizers:** the GGUF tokenizer reproduced the Hugging Face ids exactly on the full text.

| runner | PPL full split | ratio vs native [95% CI] | PPL slice (1,022) |
|---|---|---|---|
| UD-Q4_K_XL GGUF | 8.4069 | x0.9521 [0.9499, 0.9543] | 7.6250 |
| UD-IQ4_XS GGUF | 8.4939 | x0.9620 [0.9598, 0.9642] | 7.6538 |
| MLX 4-bit | 8.6477 | x0.9794 [0.9770, 0.9818] | 7.9403 |
| EctoQuant native | 8.8297 | (reference) | 8.0154 |
| EctoQuant native `--fast-prefill` | 8.8297 | x1.0000 [1.0000, 1.0000] | 8.0157 |

- **CI method:** a 95% paired bootstrap over the 567 windows, 4,000 resamples.
- **Slice:** it has only 2 windows, so it gets no interval. It also understated the MLX gap (7.94 vs 8.02 looked
  close; the full split shows a clear 2.1%).
- **Fast prefill:** `--fast-prefill` was measured on the full split rather than copied from the exact path. It gives
  the same PPL.
- **Protocol:** this extends upstream's v2 slice (512-token windows, no overlap, filtered rows). It is not the
  literature protocol, so only the rows of this table compare with each other.

## Caveats

- **First-token time is not clocked identically.**
  - Native: engine clock to the first token.
  - llama.cpp: its prompt-eval time.
  - MLX: from the call to the first streamed token, in a fresh process.
- **Settings.** Every runner was measured at its stock settings. llama.cpp used `-ngl 999 -c 4096` and greedy decoding;
  mlx-lm used its default greedy decoding.
- **Overlapping runs.** Part of the native full-split PPL run overlapped with the IQ4_XS llama_ppl run, until llama_ppl was paused.
  That changed only the wall-clock `seconds` fields in `reports/fair_baselines/ppl/*.json`, not any PPL.
- **Speed varies between sessions.** Native's median moved 4% between cooled sessions (13.31 vs 13.89 tok/s), about as
  much as the IQ4_XS margin. That is why the verdict uses only same-round ratios; within each session the order never
  flipped.
- **Single machine.** All of this is one M4 Pro laptop. The cooled numbers reproduce M3's native / Q4_K_XL ratio,
  which supports them as this machine's burst performance.

## What this means for the next steps

- **Quality is the main weakness, and it comes from the format, not the runner.** EctoQuant reproduces upstream HS-OS
  v3 (8.0154 vs upstream 8.0249 on the slice), and a same-size IQ4_XS is 3.8% better.
- **Decode bandwidth is the second weakness.** On the same machine, native moves about 180 effective GiB/s,
  IQ4_XS 186, Q4_K_XL 206 and MLX 223. Native does extra work per weight (the rotation and phase plates), so how much
  of this gap kernel work can close is an open question, not a projection.
- **To earn a place on the front,** EctoQuant needs either at least IQ4_XS-level PPL at 13 GiB, or a clear size win
  at equal quality (for example a smaller `.ecqf` matching IQ4_XS's PPL).

## Files

- `benchmarks/fair_baselines.py`: rewritten, with sessions, `--cooldown`, pre-run residency, unified memory, tie bands,
  paired speedup and `--report`.
- `benchmarks/wikitext_full_ppl.py`: new.
- `benchmarks/mlx_baseline.py`, `benchmarks/README.md`, `.gitignore` (the `reports/fair_baselines/ppl_work/` scratch).
- `reports/fair_baselines.md` (generated) and `reports/fair_baselines/`: `sessions/` (cooled) and
  `sessions_sustained/` (first runs), PPL JSON; `ppl_work/` is gitignored.
- This report.
