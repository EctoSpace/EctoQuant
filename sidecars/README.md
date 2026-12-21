# sidecars/

Non-weight files a runner needs next to an `.ecqf`. Each folder holds verbatim copies of one model's tokenizer, chat template and config files, unmodified.

| folder | source | pinned by |
|---|---|---|
| `qwen3.8-27b/` | the Qwen3.8-27B release, as shipped in the HS-OS v3 export | `provenance.sidecar_sha256` in `models/qwen3.8-27b.ecqf` |
| `qwen3.5-9b/` | the Qwen3.5-9B release, as shipped in the HS-OS v3 export | `provenance.sidecar_sha256` in `models/qwen3.5-9b/qwen3.5-9b.ecqf` |

Every runner checks these files against the hashes pinned in the `.ecqf` at load time and refuses to start on a mismatch (`python/tests/test_sidecars.py`). Do not edit them: any change breaks the pins. They keep the upstream model's license.

One exception: `qwen3.5-9b/generation_config.json` is not from the upstream release, which ships none, and the model does not pin it. It holds the sampling defaults the Qwen3.5-9B model card recommends for thinking mode (temperature 1.0, top_p 0.95, top_k 20) and is byte for byte the Qwen3.8-27B file, whose token ids are the same. Without it the runner decodes greedily, which can loop with thinking on. A request that sets its own temperature still overrides it. `vocab.json` and `merges.txt` are also pinned, but they are not copied: `tokenizer.json` already contains both, and no runner reads them.
