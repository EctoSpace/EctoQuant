# Qwen3.5-9B on the Metal runner (macOS)

Since 2026-12-19 the published 9B is a newer build (fingerprint `48082950...`, attention requantized with GPTQ, same bit widths and kernels); the measurements here are of the first build and are kept as records.

The Qwen3.5-9B file published for Windows (`EctoSpace/Qwen3.5-9B-EctoQuant`, revision 6104b15) runs unchanged on an
Apple silicon Mac. The Metal runner in `native/` already read every size from the `.ecqf` manifest (32 layers,
hidden 4096, 16 attention heads with 4 KV heads, partial RoPE 0.25, Gated DeltaNet with 16 key and 32 value heads),
so the model needed no engine change. What was added is the step interface of `native/src/ectoquant.h` (reset,
prefill, set_sampling, sample, step, position, max_ctx, is_stop, set_stop_ids), which until now only the CUDA library
exported. `ectoquant/engine_cuda.py` drives either library through it, so `ectoquant chat`, `ectoquant serve` and
`ectoquant start` run the same file on both systems. Raw numbers: [`metal_9b.json`](metal_9b.json).

## File checks

- SHA-256 of `qwen3.5-9b.ecqf` equals the Hugging Face LFS hash, `3b2bf7f4...51d42c`.
- `python/inspect_ecqf.py --deep`: PASS, 9,524 checks, 0 failed.
- The four sidecar files in `qwen3.5-9b.sidecars` match the hashes pinned in the model file and the copies in
  `sidecars/qwen3.5-9b/` byte for byte. The runner checks them again at every open.
- `identity.ecpl` binds to the model's fingerprint and holds 1,081,344 angles, all zero.

## Correctness

- Greedy, prompt "Explain in two sentences why the sky is blue.": with `identity.ecpl` the output ids, the text and
  the top 10 logits at every step are bit-identical to no cartridge.
- A 32,768 token context gives the same ids as a 4,096 token context.
- Prefix reuse: after a prompt and six generated tokens, appending more ids reuses the 24 held ones, and the greedy
  tokens that follow equal those of a fresh read of the whole sequence.
- Qwen3.8-27B on the rebuilt library: experiments/revolver_proof/check_native_stack.py passes with the same logit
  differences to the MLX reference as the committed run.
- `ectoquant start --model models/qwen3.5-9b` checks the hashes once (1,038 tensors, 9,524 checks, 2 s), then chats.
- Python engine (chat template rendered with jinja, thinking off): base, identity, base again give the same text;
  "What is the capital of Norway? Answer in one word." gives "Oslo", the answer the Windows guide expects.
- `ectoquant serve`: `/v1/cartridges` lists `identity`; OpenAI answers with `cartridges` base and identity are the
  same text; the Ollama model tag `qwen3.5-9b-ectoquant:identity` works.

## Speed and memory (48 GB M4 Pro, greedy, load average about 1)

| run | prompt tokens | prompt tok/s | decode tok/s | resident |
|---|---|---|---|---|
| sky prompt, 4,096 token context | 23 | 75 to 180 (too short to time well) | 38.3 | 5.32 GiB |
| sky prompt, 32,768 token context (the chat and serve default) | 23 | 125 | 38.7 | 7.29 GiB |
| license text, exact prefill | 982 | 265.6 | 32.9 | 5.32 GiB |
| license text, `--fast-prefill` | 982 | 286.2 | 32.9 | 5.33 GiB |

Resident is the weights mapped for the GPU (4.67 GiB) plus the process footprint, which holds the KV cache and the
attention scores and so grows with the context. A decode step reads every weight except the embedding table (one row of
its 0.95 GiB), so 3.72 GiB; at 38.3 tokens per second that is about 153 GB/s, 56% of the M4 Pro's 273 GB/s memory
bandwidth. Prompt reading was tuned for Qwen3.8-27B and not yet for
the smaller model.

## Sampling

Greedy picks the largest logit, ties to the lower id, on both libraries. With a temperature, the Metal library
applies temperature, top_k, then top_p the same way as the CUDA library and uses the same seeded generator
(xoshiro256**), so a seed gives draws from the same distribution; the draws themselves can differ between the two
libraries, because the CUDA library walks the nucleus in a different order.
