/* EctoQuant native engine: plain C ABI (ints, doubles, C strings) so any host can drive it,
 * for example the C CLI or Python through ctypes.
 *
 * Every call returns >= 0 on success and -1 on failure; ecq_last_error() describes the failure.
 * Handles are small positive integers.
 */
#ifndef ECTOQUANT_H
#define ECTOQUANT_H

#ifdef __cplusplus
extern "C" {
#endif

/* Open an .ecqf model (a wrapped model that pins its sidecars; a raw .hsos3 carries no pins and is refused).
 * metallib may be NULL or "" (default: ectoquant.metallib next to the
 * library). tokenizer_dir may be NULL or "" (default: the model file's directory). max_ctx bounds the
 * KV cache (tokens). The tokenizer folder must match the SHA-256 hashes pinned in the model's
 * provenance.sidecar_sha256 (tokenizer.json and chat_template.jinja are required). Returns a handle. */
long ecq_open(const char* model_path, const char* metallib, const char* tokenizer_dir, long max_ctx);

/* Apply an .ecpl Butterfly Phase Cartridge (verifies CRC-32, SHA-256 and the base fingerprint), replacing any
 * cartridges already applied. Returns the number of plates applied. The base weights are never changed: a cartridge
 * only sets the angles of the input rotation each layer already performs. */
long ecq_load_cartridge(long handle, const char* ecpl_path);

/* Stack one more cartridge on top of those applied: its rotation runs on the output of theirs, R2(R1(x)). Up to 16
 * rotation stages per layer in all (8 cartridges of the Qwen3.8-27B layout, whose base angles are zero). Returns the
 * number of plates in the file. Swapping between generate calls needs no reload. */
long ecq_add_cartridge(long handle, const char* ecpl_path);

/* Remove every cartridge: the model computes exactly as without one. Returns 0. */
long ecq_clear_cartridges(long handle);

/* Number of cartridges applied. */
long ecq_cartridge_count(long handle);

/* Opt-in fast prefill: on != 0 runs multi-token prompt chunks through the half-precision GEMM
 * (weights dequantized to half, float32 accumulation). Faster first token, but logits are not bit-identical to
 * the exact default path. Returns the new setting (0 or 1). */
long ecq_set_fast_prefill(long handle, long on);

/* Load the model's multi-token-prediction head (a sidecar .ecqf from experiments/mtp/build_mtp_head.py, bound to
 * the loaded model by its parent fingerprint). Generation then drafts one token per step with the head and checks
 * it with the main model in the same weight pass; the output is identical to plain greedy decoding. Returns the
 * number of head linears (8). */
long ecq_load_mtp(long handle, const char* mtp_path);

/* Greedy generation. chat != 0 wraps the prompt in the chat template with thinking disabled.
 * Writes a JSON run log (text, ids, timings, peak memory, top-10 logits per step) to out_json if it is
 * not NULL or "", prints the generated text to stdout if echo != 0. Returns the number of new tokens. */
long ecq_generate(long handle, const char* prompt, long max_new_tokens, long chat, long echo, const char* out_json);

/* Same as ecq_generate, with the prompt given as whitespace or comma separated token ids. */
long ecq_generate_ids(long handle, const char* ids, long max_new_tokens, long echo, const char* out_json);

/* Score a token-id sequence: writes the top-10 logits at every position to out_json. Returns the count. */
long ecq_score_ids(long handle, const char* ids, const char* out_json);

/* Tokenize text (no chat template) and write the ids, space separated, to out_path. Returns the count. */
long ecq_tokenize(long handle, const char* text, long chat, const char* out_path);

/* Decode throughput (tok/s) and peak resident memory (GiB) of the last generate call. */
double ecq_last_decode_tok_per_s(long handle);
double ecq_last_peak_rss_gib(long handle);

const char* ecq_last_error(void);

/* Print the last error to stderr (for hosts that cannot read a C string). Returns 0. */
long ecq_print_last_error(void);
long ecq_close(long handle);

/* Step interface, for hosts that tokenize and render the chat template themselves (ectoquant/engine_cuda.py drives either). Both
 * libraries export it: Metal (native/, macOS) and CUDA (native/cuda, Windows). With the same seed, sampling picks from
 * the same distribution on both, but the draws can differ (the CUDA library orders the nucleus differently); greedy
 * picks the largest logit, ties to the lower id. The CUDA library ships no tokenizer: there ecq_generate, ecq_tokenize, ecq_score_ids and ecq_load_mtp return -1 with an error that
 * says so, ecq_open ignores metallib, and ecq_generate_ids echoes ids, not text). A sequence lives on the handle:
 * ecq_prefill appends to it, ecq_sample picks the next id from the current logits, ecq_step feeds one id. A change of
 * cartridges clears the sequence. Ids pass as int arrays. */

/* Clear the sequence (position 0). Returns 0. */
long ecq_reset(long handle);

/* Append n prompt ids to the sequence and run them through the model. Returns the new position. */
long ecq_prefill(long handle, const int* ids, long n);

/* Sampling used by ecq_sample and ecq_generate_ids. temperature <= 0 is greedy (the default) and ignores the rest;
 * top_p outside (0, 1) and top_k <= 0 are off. seed >= 0 restarts the random stream, so the same seed and inputs
 * give the same ids; seed < 0 keeps the stream. Returns 0. */
long ecq_set_sampling(long handle, double temperature, double top_p, long top_k, long seed);

/* Pick the next id from the logits of the last prefill or step, without feeding it. Returns the id. */
long ecq_sample(long handle);

/* Feed one id (usually the one ecq_sample returned) and compute the logits after it. Returns the new position. */
long ecq_step(long handle, long id);

/* Current position (tokens in the sequence) and its limit, the max_ctx given to ecq_open. */
long ecq_position(long handle);
long ecq_max_ctx(long handle);

/* 1 when id ends a turn, else 0. By default the stop ids are the model's eos ids and the tokenizer's <|im_end|> and
 * <|endoftext|>; ecq_set_stop_ids replaces them with a whitespace or comma separated list. Returns the count. */
long ecq_is_stop(long handle, long id);
long ecq_set_stop_ids(long handle, const char* ids);

#ifdef __cplusplus
}
#endif

#endif
