# benchmarks/

`run_benchmark.py`: EctoQuant native (exact default prefill), EctoQuant native with `--fast-prefill`, and a llama.cpp 4-bit GGUF baseline (optionally also the MLX reference runner). Serial runs, greedy, same chat prompt, one warm-up each, then repeats in rotating order. Memory for the native runner is resident weight pages (mincore) plus private footprint; for llama.cpp and MLX it is maximum RSS. Logs are written with local absolute paths replaced by `.` and `~`.

```
python3 -B benchmarks/run_benchmark.py --gguf PATH/TO/baseline.gguf --repeats 3 --with-reference
```

`wikitext_ppl.py`: WikiText-2 perplexity on upstream HS-OS's exact "v2 slice" (first 1024 tokens of the official test split, two independent 512-token windows, 1022 predictions) for the native runner (exact and fast prefill), the MLX reference, and the GGUF baseline. All runners score the same token ids; the GGUF goes through `llama_ppl.c` (built with `make -C benchmarks`, links the installed `libllama`), which also checks that the GGUF tokenizer produces the same ids.

```
make -C benchmarks
python3 -B benchmarks/wikitext_ppl.py --gguf PATH/TO/baseline.gguf
```

Results land in `reports/m3_bench/results.json` and `reports/ppl_wikitext2.json`; summary in `reports/m3_report.md`.

## Fair baselines (same-size GGUF and stock mlx-lm)

`fair_baselines.py` checks whether EctoQuant is on the size / speed / quality Pareto front, or is only a smaller file. Disk is tight, so it works in sessions: download one baseline, run one session (native, native `--fast-prefill` and the new baseline, interleaved), delete the baseline, next. Each baseline is compared with the native runs of its own session. Use `--cooldown 60`: about 20 minutes of back-to-back GPU load throttles the machine and slows llama.cpp more than native, so a session without idle time measures sustained throttled speed. Memory is one metric for every runner: peak physical footprint plus the weight-file pages resident after the run (the latter only for runners that map their weights).

`wikitext_full_ppl.py` scores the full WikiText-2 test split (upstream's row filter, 512-token windows, no overlap) on identical ids for every runner; its first 1024 ids are the M3 slice, which it checks. The native runner is driven through `libectoquant.dylib` in one process and resumes per window.

```
make -C benchmarks
python3 -B benchmarks/fair_baselines.py --self-test
python3 -B benchmarks/wikitext_full_ppl.py run --runner native
python3 -B benchmarks/wikitext_full_ppl.py run --gguf PATH/SAME_SIZE.gguf
python3 -B benchmarks/fair_baselines.py --session NAME --cooldown 60 --gguf models/baselines/SAME_SIZE.gguf
python3 -B benchmarks/fair_baselines.py --session NAME --cooldown 60 --mlx models/baselines/MLX_DIR
python3 -B benchmarks/wikitext_full_ppl.py report
python3 -B benchmarks/fair_baselines.py --report
```

Results: `reports/fair_baselines/` (sessions, PPL json) and `reports/fair_baselines.md`; the M3 results are not touched.
