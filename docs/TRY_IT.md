# Try EctoQuant yourself

A step-by-step guide to running, checking and comparing the EctoQuant models on your own Mac (sections 9, 9b and 10
cover Qwen3.5-9B on a Windows PC with an NVIDIA GPU, on Linux or WSL2 with an NVIDIA GPU, and on a Mac). Every command is meant to be copied as is from the repository root. Each step says what you should see, so you can tell whether it worked.

## What you need

- An Apple silicon Mac (M1 or newer) with at least 24 GB of unified memory. 32 GB or more is more comfortable.
- macOS with the Xcode command-line tools (`xcode-select --install`).
  If `make -C native` stops with "missing Metal Toolchain", run `xcodebuild -downloadComponent MetalToolchain` once.
  Recent Xcode versions download the Metal compiler separately.
- Python 3.12 or newer for the checking tools. The inspector needs nothing beyond the standard library. The
  perplexity and speed tools also need `numpy`, `transformers` and `datasets`. With [uv](https://docs.astral.sh/uv/)
  the repository's `pyproject.toml` installs them for you: put `uv run --extra eval` (or `--extra mlx`, `--extra
  vision`, `--extra train`) in front of a `python -B ...` command.
- About 14 GB of free disk per model file.

Run one heavy job at a time (a model run, a perplexity run, a training run). Two at once can push a 48 GB Mac into
swap, and every speed number gets worse.

## The model files

| file | what it is |
|---|---|
| `models/qwen3.8-27b-v2.ecqf` | the model (13.12 GiB) |
| `models/qwen3.8-27b-v2.mtp.ecqf` | optional speed-mode head (215 MiB) |
| `models/identity.ecpl` | an all-zero cartridge (10.6 KiB): loading it changes nothing, which makes it a test |

Model files are never stored in git. Download them from Hugging Face into `models/`
([EctoSpace/Qwen3.8-27B-EctoQuant](https://huggingface.co/EctoSpace/Qwen3.8-27B-EctoQuant)):

```
hf download EctoSpace/Qwen3.8-27B-EctoQuant --local-dir models
```

`hf` comes with `pip install -U huggingface_hub`. To rebuild the files yourself, see "Rebuild the files" at the end.

## 1. Build the runner

```
make -C native
```

You should see `native/build/ectoquant` and `native/build/libectoquant.dylib` appear, with no errors.

## 2. Check that a model file is intact

```
python3 -B python/inspect_ecqf.py models/qwen3.8-27b-v2.ecqf --deep
```

The last lines should read `verify PASS: 21,014 checks passed, 0 failed` and `per-tensor content hashes verified:
2066`. This hashes all 13 GiB, so it takes a few seconds once the file is in the disk cache, longer the first time.

To see a tampered file get caught, run the tamper test. It makes a copy-on-write clone (one disk block), flips one bit
inside one weight tensor, checks that the inspector names that tensor, and deletes the clone:

```
python3 -B experiments/requant/tamper_check.py
```

Expect `"caught_by_per_tensor_hash": true`.

## 3. Ask the model something

```
native/build/ectoquant run --model models/qwen3.8-27b-v2.ecqf --tokenizer-dir sidecars/qwen3.8-27b \
    --prompt "Write a Python function is_prime(n)." --max-tokens 256
```

The answer streams to the terminal, followed by a line such as `[ectoquant] 99 new tokens, decode 13.4 tok/s`.

Useful options:
- `--fast-prefill`: faster first token for long prompts (half-precision prefill). Not bit-identical to the default, but
  measured to give the same perplexity to four decimals.
- `--prompt-file my_prompt.txt`: read a long prompt from a file.
- `--json out.json`: also write the tokens, timings and memory use to a file.
- `--max-ctx 8192`: allow a longer conversation (default 4096 tokens).

If you see `missing required sidecar models/tokenizer.json`, you left out `--tokenizer-dir sidecars/qwen3.8-27b`.
The runner looks for the tokenizer next to the model file unless told otherwise, and it refuses to guess.

## 3b. Speed mode (`--mtp`)

Add the MTP head file (the runner refuses a head made for another model file):

```
native/build/ectoquant run --model models/qwen3.8-27b-v2.ecqf --mtp models/qwen3.8-27b-v2.mtp.ecqf \
    --tokenizer-dir sidecars/qwen3.8-27b --prompt "Write a Python function is_prime(n)." --max-tokens 256
```

The answer is the same text, token for token, as without `--mtp`; it just arrives faster (measured 19.2 tok/s
instead of 13.3 on 11 everyday prompts, M4 Pro). Time to the first token stays about 0.45 s. It also works with a
cartridge (`--ecpl` and `--mtp` together). Check the identity yourself by running both with `--json` and comparing:

```
python3 -B experiments/mtp/compare_runs.py plain.json mtp.json
```

The full measurement (24 prompts, plain and speed mode alternated, cooled; about 55 minutes):

```
python3 -B experiments/mtp/spec_bench.py --suite general
python3 -B experiments/mtp/spec_bench.py --suite cartridge --ecpl experiments/dsl_cartridge/work/adapters/bfly_lr0.001_kl0_s0.ecpl
```

## 4. Check that answers are repeatable

Run the same command twice. Greedy decoding gives the same tokens every time, so the two answers must be identical.
`release/verify_install.sh` does this automatically, together with a fresh clone of the committed code, the build,
the deep check and the unit tests. Run it on the model file:

```
sh release/verify_install.sh . models/qwen3.8-27b-v2.ecqf
```

## 5. Measure the quality yourself

Quick look (two windows, about a minute):

```
python3 -B benchmarks/wikitext_full_ppl.py run --runner native --scope slice
python3 -B benchmarks/wikitext_full_ppl.py report
```

The full test split (567 windows) is what the paper reports. It takes about 70 to 80 minutes:

```
python3 -B benchmarks/wikitext_full_ppl.py run --runner native
python3 -B benchmarks/wikitext_full_ppl.py report
```

Expected: perplexity 8.641 (lower is better).

## 6. Cartridges

A cartridge is a small `.ecpl` file that changes the model's built-in rotation angles to teach it a narrow skill. It
is bound to one exact model file and refused by any other. The identity cartridge changes nothing, so the answer must
be the same as without it:

```
native/build/ectoquant run --model models/qwen3.8-27b-v2.ecqf --ecpl models/identity.ecpl --tokenizer-dir sidecars/qwen3.8-27b --prompt "hi" --max-tokens 8
```

Train your own from a JSON Lines file of `{"prompt": ..., "completion": ...}` pairs (see `trainer/README.md`). This
short run (3 steps, about 7 minutes) only checks that training works; drop `--max-steps` for a real cartridge:

```
python3 -B trainer/train_cartridge.py --data trainer/examples/toyl_sample.jsonl --out toyl.ecpl --max-steps 3
native/build/ectoquant run --model models/qwen3.8-27b-v2.ecqf --ecpl toyl.ecpl --tokenizer-dir sidecars/qwen3.8-27b --prompt "Say hello." --max-tokens 8
```

It should print `30 plates applied`. The trainer needs about 12 GB of memory and `pip install torch transformers
datasets numpy`.

## 7. Where every number comes from

| claim | file |
|---|---|
| speed, memory, quality of all runners | `reports/fair_baselines/results.json`, `reports/fair_baselines/ppl/summary.json` |
| v2 perplexity per window | `reports/fair_baselines/ppl/ectoquant_native_qwen3_8_27b_v2__full.json` |
| v2 checks, refusal, sample output | `experiments/requant/results/` |
| cartridge vs LoRA | `experiments/dsl_cartridge/results/` |
| audio cartridge vs LoRA (ACE-Step 1.5) | `experiments/audio_cartridge/results/summary.json`, `experiments/audio_cartridge/results/spectral_balance.json`, `reports/audio_cartridge.md` |
| speed mode (MTP head): speed, acceptance, identity | `experiments/mtp/results/spec_bench_general.json`, `experiments/mtp/results/spec_bench_cartridge.json`, `experiments/mtp/results/verify_step_bench.txt` |
| lossless floor, vision | `experiments/mtp/results/`, `experiments/lossless/results/`, `experiments/vision/results/` |
| method and discussion | `paper/whitepaper.md` |

The web page (`site/EctoQuant/index.html`, open it in a browser) is generated from these same files by
`python3 -B site/build_data.py`.

## 8. Qwen4-35B-A3B (48 GB Mac, chat, images, speed mode)

The quickest way is the `ectoquant` command, one line each:

```
uv run ectoquant doctor
uv run ectoquant start
uv run ectoquant serve
```

`doctor` checks this computer, `start` finds the model and names it on its first line (with several it asks which
one; with none it offers to download it, shows the link and the folder for the files, or takes a folder you already
have and remembers it), checks every tensor hash once and opens a chat that remembers the conversation, and `serve` runs an OpenAI- and Ollama-compatible server on
`http://127.0.0.1:11434` for chat apps and editors (see "Use it from other apps" in the README). The steps below use
the research runner directly, which also answers questions about images and measures speed mode.
`uv run ectoquant models` lists the models found and where it looked; `--models-dir FOLDER` on `start`, `chat`,
`serve` or `models` adds a folder.

The second model has its own MLX runner and guide: [`experiments/qwen4/README.md`](../experiments/qwen4/README.md).
It needs `pip install mlx mlx-lm transformers torch pillow jinja2 tokenizers` (and `datasets` for perplexity). Download the model and its side files
([EctoSpace/Qwen4-35B-A3B-EctoQuant](https://huggingface.co/EctoSpace/Qwen4-35B-A3B-EctoQuant)) into `models/`:

```
hf download EctoSpace/Qwen4-35B-A3B-EctoQuant --local-dir models
python3 -B experiments/qwen4/mlx_qwen4.py verify
python3 -B experiments/qwen4/mlx_qwen4.py chat --prompt "Write a haiku about the sea."
python3 -B experiments/qwen4/mlx_qwen4.py chat --prompt "Write a haiku about the sea." --effort off
python3 -B experiments/qwen4/mlx_qwen4.py image --image photo.png --question "What is in this picture?"
python3 -B experiments/qwen4/mlx_qwen4.py mtp --k 1
```

`verify` should end with `"bad": 0`. `chat` thinks first and writes up to 1,024 tokens (`--max`); `--effort off`
answers directly. On a 48 GB M4 Pro, expect about 34 tokens per second in chat and peak memory near 20 GiB; an image
takes about 7 s to encode before the answer starts; `mtp --k 1` should show about 41 tokens per second with 80% of the
guesses accepted. Its numbers and their result files are listed in `Qwen4-35B-EctoQuant-Research.md`.

## 9. Qwen3.5-9B on Windows (NVIDIA RTX 50 series)

What you need: Windows (measured on Windows 11), an RTX 50 series GPU with 8 GB or more (the runner is built for
compute capability 12.0 and nothing else), CUDA 13.0, Visual Studio 2022 or newer with the C++ tools,
[uv](https://docs.astral.sh/uv/) and about 5 GB of free disk. One line each, in cmd or PowerShell from the repository
root:

```
native\cuda\build.bat
uvx --from huggingface_hub hf download EctoSpace/Qwen3.5-9B-EctoQuant --local-dir models\qwen3.5-9b
uv run ectoquant doctor
uv run ectoquant chat
uv run ectoquant serve
```

- `build.bat` should end with `Linking CXX shared library ectoquant.dll` (13 steps; from a fresh clone it took 21 s on
  an i9-10850K). `native\cuda\build\smoke_sm120.exe` then checks the GPU kernels and should report 0 mismatches.
- Other NVIDIA GPUs (UNTESTED): `set ECTOQUANT_CUDA_ARCHS=89-real` (RTX 40), `86-real` (RTX 30), `80-real` (A100) or a
  list such as `80-real;86-real;89-real;120-real` before `build.bat`. The script prints the list it builds for and
  passes it on every run, so after `set ECTOQUANT_CUDA_ARCHS=` it builds `120-real` again.
- The download puts the model and its tokenizer files (`qwen3.5-9b.sidecars`) in `models\qwen3.5-9b`. The runner
  checks their SHA-256 hashes against the model file and refuses changed ones.
- `doctor` should show the Qwen3.5-9B row as YES on an RTX 5080 (UNTESTED on other RTX 50 cards).
- `chat` should answer "What is the capital of Norway? Answer in one word." with "Oslo". It uses a 32,768 token
  context by default (about 6 GiB of GPU memory).
- `serve` answers on `http://127.0.0.1:11434/v1` (OpenAI) and `http://127.0.0.1:11434` (Ollama), model name
  `qwen3.5-9b-ectoquant`.
- Cartridges: add `--ecpl models\qwen3.5-9b\identity.ecpl` to `chat` or `serve` (an `.ecpl` path or a name from
  `models\cartridges\`; give it again to stack more). With `--temperature 0` the identity cartridge must give exactly
  the same answers as no cartridge. `ECTOQUANT_CARTRIDGES` adds folders, separated by `;`, to search for cartridges by name.
- Sampling: `chat` and `serve` use the model's `generation_config.json` (temperature 1.0, top_p 0.95, top_k 20)
  unless you set a temperature; `--temperature 0` in `chat`, or `temperature: 0` in a request, gives the same answer
  every time.

On an RTX 5080, expect about 1,400 tokens per second reading a prompt and about 120 writing (measured greedy, in chat). Every number,
the run that produced it and the checks against Hugging Face `transformers`: [`reports/cuda_phase3_9b.md`](../reports/cuda_phase3_9b.md).

## 9b. Qwen3.5-9B on Linux or WSL2 (NVIDIA)

Measured on WSL2 (Ubuntu 22.04, kernel 6.18) with an RTX 5080: every command below, `chat`, `serve` and the test suite
passed (summarized in [`CHANGELOG.md`](../CHANGELOG.md)). Native Linux (not WSL2) and other GPUs are
UNTESTED. What you need: an NVIDIA driver (on WSL2 the Windows driver is shared with Linux, so do not install a Linux
driver), CUDA 12.8 or newer for RTX 50 (`sm_120`; 12.0 or newer for RTX 30/40), CMake 3.24 or newer, gcc or g++,
[uv](https://docs.astral.sh/uv/) and about 5 GB of free disk.

Ubuntu's own packages are too old (Ubuntu 22.04 has CUDA 11.5 and CMake 3.22). Install CUDA from NVIDIA's repository
(on WSL2 use the `wsl-ubuntu` repository and install only `cuda-toolkit-12-8`, not `cuda` or a driver; on native
Ubuntu use the `ubuntu2204` repository), and CMake with uv, which needs no sudo. Run each line on its own, because
`sudo` asks for your password:

```
wget https://developer.download.nvidia.com/compute/cuda/repos/wsl-ubuntu/x86_64/cuda-keyring_1.1-1_all.deb
sudo dpkg -i cuda-keyring_1.1-1_all.deb && sudo apt-get update && sudo apt-get install -y cuda-toolkit-12-8
uv tool install cmake
export PATH=/usr/local/cuda-12.8/bin:$HOME/.local/bin:$PATH
```

Then, from the repository root:

```
bash native/cuda/build.sh
uvx --from huggingface_hub hf download EctoSpace/Qwen3.5-9B-EctoQuant --local-dir models/qwen3.5-9b
uv run ectoquant doctor
uv run ectoquant chat
uv run ectoquant serve
```

- `build.sh` reads the GPU's compute capability from `nvidia-smi` and should end with
  `built .../libectoquant.so and .../ecq_cuda` (about 1 minute on 16 threads). Set `ECTOQUANT_CUDA_ARCHS` (or
  `ECQ_CUDA_ARCH`), for example `89-real`, to build for another GPU; unset it to return to the detected one.
  `native/cuda/build/smoke_sm120` then checks the GPU kernels and should report 0 mismatches.
- `doctor` should show the Qwen3.5-9B row as YES on WSL2 with an RTX 5080 (UNTESTED on native Linux and other GPUs).
  Without a model, `start`, `chat` and `models` print the download command above.
- `chat` should answer "What is the capital of Norway? Answer in one word." with "Oslo", and `serve` answers on the
  same two APIs as on Windows. With `--temperature 0` the answers with fp16 and `--kv-f32` KV caches, and with and
  without `--ecpl models/qwen3.5-9b/identity.ecpl`, were the same text, token for token.
- On WSL2, keep the model on the Linux file system (for example under `~`): it loaded in about 3 s there, against
  30 to 55 s from a Windows drive through `/mnt/c`.
- Tests: `python3 -B python/tests/test_sidecars.py --model models/qwen3.5-9b/qwen3.5-9b.ecqf` (the CUDA runner refuses
  changed or missing tokenizer files) and
  `uv run --extra eval python -B python/tests/test_tokenizer.py --model models/qwen3.5-9b/qwen3.5-9b.ecqf` (the CUDA
  runner's chat prompts match Hugging Face `transformers`) run on Linux; their Metal and MLX parts are skipped.

On an RTX 5080 under WSL2, expect about 105 tokens per second writing (the same as on Windows 11;
`ecq_cuda generate` measured 106 to 108), with 7.0 GiB of GPU memory in use at the default 32,768 token context.

## 10. Qwen3.5-9B on a Mac (Metal runner)

What you need: an Apple silicon Mac with 16 GB or more, the Xcode command-line tools, [uv](https://docs.astral.sh/uv/)
and about 5 GB of free disk. One line each, from the repository root:

```
make -C native
uvx --from huggingface_hub hf download EctoSpace/Qwen3.5-9B-EctoQuant --local-dir models/qwen3.5-9b
uv run python -B python/inspect_ecqf.py models/qwen3.5-9b/qwen3.5-9b.ecqf --deep
uv run ectoquant chat --model models/qwen3.5-9b
uv run ectoquant serve --model models/qwen3.5-9b
```

- `inspect_ecqf.py --deep` should end with `PASS: 9,524 checks passed, 0 failed`. The runner also checks the
  tokenizer files in `qwen3.5-9b.sidecars` against the hashes in the model file and refuses changed ones.
- `doctor` should show the Qwen3.5-9B row as YES (Metal runner).
- `chat` should answer "What is the capital of Norway? Answer in one word." with "Oslo". `/use identity` loads
  `models/qwen3.5-9b/identity.ecpl`, which with `--temperature 0` must give exactly the same answers as no cartridge.
- `serve` answers on the same two APIs as on Windows, model name `qwen3.5-9b-ectoquant`.

On a 48 GB M4 Pro, expect about 38 tokens per second writing and about 266 reading a 982 token prompt, with 7.3 GiB
resident at the default 32,768 token context: [`reports/metal_9b.md`](../reports/metal_9b.md).

## Rebuild the files

- Qwen3.8-27B: the released file was built from an earlier internal quantization that is not published, by
  re-quantizing attention and DeltaNet with GPTQ (`experiments/requant/build_v2.py`). That script is here for
  reading, but it needs the unpublished file, so the Qwen3.8-27B file cannot be rebuilt from the original weights
  with this repository alone. Its hashes can still be checked with `inspect_ecqf.py --deep`.
- MTP head: `python3 -B experiments/mtp/build_mtp_head.py --model models/qwen3.8-27b-v2.ecqf --out models/qwen3.8-27b-v2.mtp.ecqf`.
  Needs the last original shard (`model-00018-of-00018.safetensors`) in `models/hf_orig/`; takes a few seconds.
