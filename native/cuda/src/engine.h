// CUDA forward pass of a Qwen3.5 hybrid text model (Gated DeltaNet + gated full attention) stored as .ecqf.
// Every shape comes from the manifest text_config and the module table; the RoPE settings and the EOS ids come from
// the text_config when present, else from the config.json sidecar whose SHA-256 the manifest records.
#pragma once

#include <cuda_runtime.h>

#include <cstdint>
#include <map>
#include <memory>
#include <string>
#include <vector>

#include "ecpl.h"
#include "ecqf.h"
#include "qlinear.cuh"

namespace ecq::cuda {

struct TextConfig {
    uint32_t layers = 0, hidden = 0, inter = 0, vocab = 0;
    float eps = 0.f;
    std::vector<uint8_t> full;  // per layer in order: 1 full_attention, 0 linear_attention
    uint32_t heads = 0, kv_heads = 0, head_dim = 0;
    uint32_t lin_k_heads = 0, lin_v_heads = 0, lin_k_dim = 0, lin_v_dim = 0, conv_k = 0;
    double rope_theta = 0.0;
    double partial_rotary = 0.0;
    uint32_t rot_dim = 0;
    std::string rope_source;  // where rope_theta and partial_rotary_factor were read
    std::vector<int32_t> eos;
    std::string eos_source;
};

// Reads the text geometry from the manifest. config_path names the config.json sidecar; it is used only for keys the
// manifest lacks, and only after its SHA-256 matches manifest.ecqf.provenance.sidecar_sha256["config.json"].
// An empty config_path skips the sidecar. A missing required key is an error, never a default.
bool read_text_config(const Model& model, const std::string& config_path, TextConfig& c, std::string& err);

struct EngineOptions {
    uint32_t max_ctx = 4096;     // KV cache rows per full attention layer (bounded by device memory only)
    uint32_t max_chunk = 256;    // most tokens per prefill pass; longer prompts run in several passes
    bool all_logits = false;     // lm_head over every prompt row (verification) instead of the last row only
    bool kv_f16 = true;          // KV cache in fp16 (half the memory); false keeps it in f32. Attention math is f32.
};

// Optional per stage dumps for verification: each tag's rows are appended across passes to dir/tag.f32 (raw f32).
struct DumpSink {
    std::string dir;
    std::string prefix;  // prepended to every tag, e.g. "dec_" for decode steps
    bool enabled() const { return !dir.empty(); }
};

class Engine {
public:
    Engine();  // out of line: Layer is complete only in engine.cu
    ~Engine();
    Engine(const Engine&) = delete;
    Engine& operator=(const Engine&) = delete;

    // model must outlive the engine: cartridges are checked against its module table and fingerprint.
    bool load(const Model& model, const TextConfig& cfg, const EngineOptions& opt, std::string& err);

    // Cartridges (Revolver: swap without reloading; Shotgun: stack R_n(...R_1(x))). load_cartridge replaces the stack
    // with one file, add_cartridge puts one more on top, clear_cartridges returns to the base plates. They return the
    // plate count of the file read (0 for clear), or -1 with err set and the previous stack still applied. Only the
    // rotation angles change; the quantized weights are never written. A change drops the decode graph and resets the
    // sequence, since cached state was computed with the old rotation.
    long load_cartridge(const std::string& path, std::string& err);
    long add_cartridge(const std::string& path, std::string& err);
    long clear_cartridges(std::string& err);
    long cartridge_count() const { return static_cast<long>(cartridges_.size()); }
    // "none", or the cartridge names in application order joined by " + ".
    std::string cartridge_label() const;
    // Most rotation stages any module runs now.
    uint32_t max_stage_count() const;

    // Clears the sequence: position 0, zero DeltaNet and conv states. Stream ordered.
    bool reset(std::string& err);
    // Prefills ids (any length up to max_ctx minus the current position), then writes the greedy next id to the device
    // token slot. Returns false on error.
    bool prefill(const std::vector<int32_t>& ids, const DumpSink* dump, std::string& err);
    // One greedy decode step from the device token slot, through a CUDA Graph captured on first use (use_graph) or
    // plain launches. The produced id lands in the device token slot; read it with last_token().
    bool decode_step(bool use_graph, const DumpSink* dump, std::string& err);
    bool last_token(int32_t& id, std::string& err);
    // Copies the logits row the greedy id was taken from (the last row of the last pass) to the host.
    bool last_logits(std::vector<float>& out, std::string& err);
    // Same row into dst, which holds config().vocab floats (pinned memory makes the copy faster).
    bool copy_last_logits(float* dst, std::string& err);
    // Replaces the id in the device token slot, which the next decode_step reads: a sampled id in place of the greedy
    // one. Stream ordered; id must be inside the vocabulary.
    bool set_token(int32_t id, std::string& err);
    uint32_t position() const { return host_pos_; }

    cudaStream_t stream() const { return stream_; }
    uint64_t device_bytes() const { return dev_bytes_; }
    uint64_t weight_bytes() const { return weight_bytes_; }
    const TextConfig& config() const { return cfg_; }
    const EngineOptions& options() const { return opt_; }

private:
    struct Layer;

    template <typename T>
    bool alloc(T*& p, size_t count, std::string& err, const char* what);
    bool upload_dense(const Model& m, const std::string& name, size_t expect, float*& dst, std::string& err);
    bool forward(uint32_t n, bool need_logits, const DumpSink* dump, std::string& err);
    bool run_linear(Layer& L, uint32_t n, std::string& err);
    bool run_full(Layer& L, uint32_t n, std::string& err);
    bool run_mlp(Layer& L, uint32_t n, std::string& err);
    bool dump_rows(const DumpSink* dump, const std::string& tag, const float* d, size_t count, std::string& err);
    bool qmv(QLinear& q, const float* x, uint32_t n, float* y, std::string& err);
    bool apply_cartridges(const std::vector<Cartridge>& stack, std::string& err);
    void drop_graph();

    const Model* model_ = nullptr;
    std::map<std::string, QLinear*> qmap_;  // every qlinear by module name
    std::vector<Cartridge> cartridges_;      // applied, in order
    TextConfig cfg_;
    EngineOptions opt_;
    cudaStream_t stream_ = nullptr;
    std::vector<void*> allocs_;
    uint64_t dev_bytes_ = 0, weight_bytes_ = 0;

    int8_t* d_embed_q_ = nullptr;
    uint16_t* d_embed_s_ = nullptr;
    std::vector<std::unique_ptr<Layer>> layers_;
    float* d_final_norm_ = nullptr;
    std::unique_ptr<QLinear> lm_head_;
    float* d_inv_freq_ = nullptr;

    // Activations, [max_chunk, width] each.
    float *d_x_ = nullptr, *d_h_ = nullptr, *d_a_ = nullptr, *d_b_ = nullptr, *d_c_ = nullptr, *d_d_ = nullptr;
    float *d_e_ = nullptr;
    float *d_g_ = nullptr, *d_beta_ = nullptr;
    float *d_xr_ = nullptr, *d_xsum_ = nullptr;  // shared qlinear workspace
    float* d_logits_ = nullptr;
    int32_t* d_ids_ = nullptr;   // [max_chunk] token ids of the current pass; slot 0 also holds the greedy next id
    int32_t* d_pos_ = nullptr;   // [1] position of the first token of the current pass
    int32_t* h_tok_ = nullptr;   // pinned host slot for last_token()
    uint32_t host_pos_ = 0;
    uint32_t logits_rows_ = 0;   // rows the last pass left in d_logits_

    // Split attention (engine.cu): kernel for this head grouping and cache type, its shared memory, the decode split
    // count, and the per split partials [rows, hd] sums with their (max, sum) pairs.
    void (*attn_split_)(const float*, const void*, const void*, const int32_t*, uint32_t, uint32_t, uint32_t, float,
                        uint32_t, float2*, float*) = nullptr;
    size_t attn_split_smem_ = 0;
    uint32_t attn_dec_splits_ = 0;
    float2* d_part_ml_ = nullptr;
    float* d_part_acc_ = nullptr;

    cudaGraph_t graph_ = nullptr;
    cudaGraphExec_t graph_exec_ = nullptr;
};

}  // namespace ecq::cuda
