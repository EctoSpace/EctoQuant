// EctoQuant native engine: full Qwen3.5 hybrid forward pass (48 Gated DeltaNet + 16 gated full-attention
// layers) on Metal, reading every weight in place from the mmap'd .ecqf / .hsos3. C ABI in ectoquant.h.
#include "ectoquant.h"
#include "ecq_core.h"
#include "ecq_tokenizer.h"

#import <CommonCrypto/CommonDigest.h>
#include <mach/mach.h>
#include <zlib.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <map>
#include <memory>
#include <set>
#include <sstream>

using namespace ecq;

namespace {

thread_local std::string g_err;

long fail(const std::string& e) {
    g_err = e;
    return -1;
}

std::string sha256_file_hex(const std::string& path, bool& ok) {
    NSData* d = [NSData dataWithContentsOfFile:[NSString stringWithUTF8String:path.c_str()] options:NSDataReadingMappedIfSafe error:nil];
    ok = d != nil;
    if (!ok) return "";
    unsigned char sha[CC_SHA256_DIGEST_LENGTH];
    CC_SHA256(d.bytes, (CC_LONG)d.length, sha);
    char hex[2 * CC_SHA256_DIGEST_LENGTH + 1];
    for (int i = 0; i < CC_SHA256_DIGEST_LENGTH; ++i) snprintf(hex + 2 * i, 3, "%02x", sha[i]);
    return hex;
}

// Sidecars the native runner depends on: the BPE tables, and the chat template it implements in code.
// Both must be pinned by the model's provenance.sidecar_sha256 and match; every other pinned file that is
// present in the directory must match too. Fails closed.
bool verify_sidecars(NSDictionary* manifest, const std::string& dir, std::string& err) {
    NSDictionary* pins = manifest[@"ecqf"][@"provenance"][@"sidecar_sha256"];
    if (![pins isKindOfClass:[NSDictionary class]] || pins.count == 0) {
        err = "model carries no pinned sidecar hashes (provenance.sidecar_sha256); wrap it with python/wrap_ecqf.py";
        return false;
    }
    for (NSString* need in @[ @"tokenizer.json", @"chat_template.jinja" ]) {
        if (!pins[need]) { err = std::string("sidecar ") + need.UTF8String + " is not pinned by the model"; return false; }
    }
    for (NSString* name in pins) {
        const std::string path = dir + name.UTF8String;
        const bool required = [name isEqualToString:@"tokenizer.json"] || [name isEqualToString:@"chat_template.jinja"];
        bool ok = false;
        const std::string got = sha256_file_hex(path, ok);
        if (!ok) {
            if (required) { err = "missing required sidecar " + path; return false; }
            continue;
        }
        if (got != [pins[name] UTF8String]) {
            err = "sidecar SHA-256 mismatch for " + path + " (pinned " + [pins[name] UTF8String] + ", found " + got + ")";
            return false;
        }
    }
    return true;
}

double phys_footprint_gib() {
    task_vm_info_data_t info;
    mach_msg_type_number_t n = TASK_VM_INFO_COUNT;
    if (task_info(mach_task_self(), TASK_VM_INFO, (task_info_t)&info, &n) != KERN_SUCCESS) return 0;
    return info.phys_footprint / 1073741824.0;
}

struct Layer {
    bool linear = false;
    BufRef in_ln, post_ln;
    QLinear gate, up, down;
    // Gated DeltaNet
    QLinear qkv, z, out;
    BufRef wa, wb, A_log, dt_bias, conv_w, norm_w;
    id<MTLBuffer> conv_state = nil, rec_state = nil;
    id<MTLBuffer> conv_snap = nil, rec_snap = nil;  // state after the next-to-last verify row (speculative rollback)
    // gated full attention
    QLinear q, k, v, o;
    BufRef q_norm, k_norm;
    id<MTLBuffer> kc = nil, vc = nil;
};

struct NormParams { uint32_t dim, in_stride, out_stride, plus_one; float eps; uint32_t pad; };
struct DenseParams { uint32_t out_dim, in_dim, y_stride, y_offset; };
struct DeltaParams { uint32_t T, n_k_heads, n_v_heads, dk, dv, conv_dim, ab_stride; };
struct AttnPrepParams { uint32_t T, pos0, n_heads, n_kv, head_dim, rot, max_ctx; float eps; uint32_t rope_off; };

struct TopK {
    std::vector<std::pair<uint32_t, float>> v;
};

TopK topk10(const float* x, size_t n) {
    std::vector<std::pair<uint32_t, float>> best;
    best.reserve(11);
    for (size_t i = 0; i < n; ++i) {
        if (best.size() < 10 || x[i] > best.back().second) {
            auto it = std::upper_bound(best.begin(), best.end(), x[i],
                                       [](float val, const std::pair<uint32_t, float>& e) { return val > e.second; });
            best.insert(it, {(uint32_t)i, x[i]});
            if (best.size() > 10) best.pop_back();
        }
    }
    return {best};
}

std::string json_escape(const std::string& s) {
    std::string o;
    for (unsigned char c : s) {
        switch (c) {
            case '"': o += "\\\""; break;
            case '\\': o += "\\\\"; break;
            case '\n': o += "\\n"; break;
            case '\r': o += "\\r"; break;
            case '\t': o += "\\t"; break;
            default:
                if (c < 0x20) {
                    char b[8];
                    snprintf(b, sizeof b, "\\u%04x", c);
                    o += b;
                } else {
                    o.push_back((char)c);
                }
        }
    }
    return o;
}

std::string topk_json(const TopK& t) {
    std::ostringstream s;
    s << "[";
    for (size_t i = 0; i < t.v.size(); ++i) {
        char b[64];
        snprintf(b, sizeof b, "%s[%u,%.6f]", i ? "," : "", t.v[i].first, t.v[i].second);
        s << b;
    }
    s << "]";
    return s.str();
}

std::vector<uint32_t> parse_ids(const char* s) {
    std::vector<uint32_t> ids;
    std::string cur;
    for (const char* p = s; ; ++p) {
        if (*p >= '0' && *p <= '9') {
            cur.push_back(*p);
        } else {
            if (!cur.empty()) ids.push_back((uint32_t)std::stoul(cur));
            cur.clear();
            if (!*p) break;
        }
    }
    return ids;
}

class Engine {
public:
    bool open(const std::string& model_path, const std::string& metallib, const std::string& tok_dir, uint32_t max_ctx);
    // Cartridges: load replaces the stack with one file, add stacks one more on top, clear returns to the base.
    // Each returns the number of plates in the file (0 for clear), or -1.
    long load_cartridge(const std::string& path);
    long add_cartridge(const std::string& path);
    long clear_cartridges();
    long cartridge_count() const { return (long)cartridges_.size(); }
    void reset();
    // Load the multi-token-prediction head sidecar (experiments/mtp/build_mtp_head.py); generate() then decodes
    // speculatively (one drafted token per step, checked by the main model), with output identical to plain greedy.
    long load_mtp(const std::string& path);
    // Run T tokens through the model. If all_logits, logits for every token are left in logits_ (T x V);
    // otherwise only the last token's logits (1 x V).
    // verify (2 <= T <= 4, all_logits): every row is computed with the same kernels and arithmetic as a one-token
    // decode step, and the recurrent state after row T - 2 is kept so rollback_last() can undo row T - 1.
    void forward(const uint32_t* ids, uint32_t T, bool all_logits, bool verify = false);
    void rollback_last();
    // MTP head over T rows: row t combines the main model's hidden state h_[h_row0 + t] with embed(next_ids[t]).
    // Appends T rows to the head's KV cache; with want_logits, the last row's logits are left in m_logits_.
    void mtp_forward(const uint32_t* next_ids, uint32_t T, uint32_t h_row0, bool want_logits);
    uint32_t mtp_draft() const;
    long generate(const std::vector<uint32_t>& prompt, long max_new, bool echo, const std::string& out_json);
    long score(const std::vector<uint32_t>& ids, const std::string& out_json);
    const float* logits(uint32_t row) const { return (const float*)logits_.contents + (size_t)row * V_; }

    // Step interface (ectoquant.h): the caller renders and tokenizes; prefill appends ids, sample picks the next id
    // from the current logits, step feeds one id. Each returns the new position, the id, or -1.
    long prefill(const int32_t* ids, long n);
    long sample();
    long step(long id);
    uint32_t position() const { return pos_; }
    uint32_t max_ctx() const { return max_ctx_; }
    std::set<int32_t> stops;  // ids that end a turn: the model's eos ids, <|im_end|> and <|endoftext|>
    double temperature = 0.0, top_p = 1.0;
    long top_k = 0;
    struct Rng {  // xoshiro256** seeded through splitmix64, the generator of the CUDA library
        uint64_t s[4] = {1, 2, 3, 4};
        static uint64_t rotl(uint64_t x, int k) { return (x << k) | (x >> (64 - k)); }
        void seed(uint64_t v) {
            for (auto& w : s) {
                v += 0x9e3779b97f4a7c15ull;
                uint64_t z = v;
                z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
                z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
                w = z ^ (z >> 31);
            }
        }
        uint64_t next() {
            const uint64_t r = rotl(s[1] * 5, 7) * 9, t = s[1] << 17;
            s[2] ^= s[0];
            s[3] ^= s[1];
            s[1] ^= s[2];
            s[0] ^= s[3];
            s[2] ^= t;
            s[3] = rotl(s[3], 45);
            return r;
        }
        double uniform() { return (double)(next() >> 11) * (1.0 / 9007199254740992.0); }  // [0, 1)
    } rng;

    Gpu g;
    Model m;
    Tokenizer tok;
    double last_tps = 0, last_rss = 0;
    double open_seconds = 0;
    bool fast_prefill = false;  // opt-in half-precision prefill GEMM (not bit-identical to the reference)
    std::map<std::string, double> prof_;  // ECQ_PROFILE: GPU seconds per forward section
    id<MTLResidencySet> residency_ = nil;  // weight windows made resident at open, outside the timed prefill
    std::string model_path, cartridge = "none", mtp_path = "none";
    // speculative decoding statistics of the last generate()
    long spec_drafts = 0, spec_accepted = 0;
    double mtp_seconds = 0;  // wall time spent in mtp_forward during decode

private:
    void qlin(id<MTLComputeCommandEncoder> e, const QLinear& q, id<MTLBuffer> x, NSUInteger xo, id<MTLBuffer> y,
              NSUInteger yo, uint32_t T, bool acc) {
        encode_qlinear(g, e, q, scratch_, x, xo, y, yo, T, acc, fast_prefill, verify_);
    }
    void rmsnorm(id<MTLComputeCommandEncoder> e, id<MTLBuffer> x, NSUInteger xo, const BufRef& w, id<MTLBuffer> out,
                 uint32_t rows, uint32_t dim, uint32_t in_stride, uint32_t out_stride, bool plus_one, NSUInteger oo = 0);
    void copy_buf(id<MTLComputeCommandEncoder> e, id<MTLBuffer> src, id<MTLBuffer> dst);
    void dense(id<MTLComputeCommandEncoder> e, const BufRef& w, uint32_t out, uint32_t in, id<MTLBuffer> x,
               id<MTLBuffer> y, uint32_t T, uint32_t y_stride, uint32_t y_off);
    bool load_layer(int i, std::string& err);
    BufRef bindw(const std::string& n) { return m.bind(n); }

    uint32_t L_ = 0, D_ = 0, I_ = 0, V_ = 0, nh_ = 0, nkv_ = 0, hd_ = 0, rot_ = 0;
    uint32_t lk_ = 0, lv_ = 0, dk_ = 0, dv_ = 0, conv_dim_ = 0, conv_k_ = 0;
    float eps_ = 1e-6f;
    uint32_t max_ctx_ = 4096, chunk_ = 128, pos_ = 0;
    std::vector<Layer> layers_;
    QLinear lm_head_;
    BufRef embed_q_, embed_s_, final_norm_;
    std::map<std::string, QLinear*> qmap_;
    struct CartridgePlate {
        std::vector<float> delta;  // [stages, in / 2] angle changes, int8 times scale
    };
    struct LoadedCartridge {
        std::string path;
        std::map<std::string, CartridgePlate> plates;
    };
    std::vector<LoadedCartridge> cartridges_;  // in application order
    bool parse_cartridge(const std::string& path, LoadedCartridge& out);
    bool apply_cartridges();
    QScratch scratch_;
    id<MTLBuffer> ids_ = nil, h_ = nil, xn_ = nil, big1_ = nil, big2_ = nil, conv_out_ = nil, core_ = nil, core2_ = nil,
                  ab_ = nil, qbuf_ = nil, kx_ = nil, vx_ = nil, scores_ = nil, logits_ = nil, inv_freq_ = nil;
    bool verify_ = false;

    // MTP head (sidecar .ecqf), loaded by load_mtp
    bool mtp_ = false;
    Model mtp_m_;
    QLinear m_fc_, m_q_, m_k_, m_v_, m_o_, m_gate_, m_up_, m_down_;
    BufRef m_pre_e_, m_pre_h_, m_in_ln_, m_post_ln_, m_qn_, m_kn_, m_norm_;
    id<MTLBuffer> m_kc_ = nil, m_vc_ = nil, m_h_ = nil, m_cat_ = nil, m_ids_ = nil, m_logits_ = nil;
    uint32_t mpos_ = 0;
};

bool Engine::load_layer(int i, std::string& err) {
    Layer& Ly = layers_[i];
    std::string p = "model.layers." + std::to_string(i) + ".";
    Ly.in_ln = bindw(p + "input_layernorm.weight");
    Ly.post_ln = bindw(p + "post_attention_layernorm.weight");
    if (!resolve_qlinear(m, g, p + "mlp.gate_proj", Ly.gate, err) || !resolve_qlinear(m, g, p + "mlp.up_proj", Ly.up, err) ||
        !resolve_qlinear(m, g, p + "mlp.down_proj", Ly.down, err))
        return false;
    qmap_[Ly.gate.name] = &Ly.gate;
    qmap_[Ly.up.name] = &Ly.up;
    qmap_[Ly.down.name] = &Ly.down;
    if (Ly.linear) {
        std::string a = p + "linear_attn.";
        if (!resolve_qlinear(m, g, a + "in_proj_qkv", Ly.qkv, err) || !resolve_qlinear(m, g, a + "in_proj_z", Ly.z, err) ||
            !resolve_qlinear(m, g, a + "out_proj", Ly.out, err))
            return false;
        qmap_[Ly.qkv.name] = &Ly.qkv;
        qmap_[Ly.z.name] = &Ly.z;
        qmap_[Ly.out.name] = &Ly.out;
        Ly.wa = bindw(a + "in_proj_a.weight");
        Ly.wb = bindw(a + "in_proj_b.weight");
        Ly.A_log = bindw(a + "A_log");
        Ly.dt_bias = bindw(a + "dt_bias");
        Ly.conv_w = bindw(a + "conv1d.weight");
        Ly.norm_w = bindw(a + "norm.weight");
        if (m.tensor(a + "conv1d.weight").shape[0] != conv_dim_) { err = "conv1d shape mismatch"; return false; }
        Ly.conv_state = [g.dev newBufferWithLength:(size_t)(conv_k_ - 1) * conv_dim_ * 4 options:MTLResourceStorageModeShared];
        Ly.rec_state = [g.dev newBufferWithLength:(size_t)lv_ * dk_ * dv_ * 4 options:MTLResourceStorageModeShared];
    } else {
        std::string a = p + "self_attn.";
        if (!resolve_qlinear(m, g, a + "q_proj", Ly.q, err) || !resolve_qlinear(m, g, a + "k_proj", Ly.k, err) ||
            !resolve_qlinear(m, g, a + "v_proj", Ly.v, err) || !resolve_qlinear(m, g, a + "o_proj", Ly.o, err))
            return false;
        qmap_[Ly.q.name] = &Ly.q;
        qmap_[Ly.k.name] = &Ly.k;
        qmap_[Ly.v.name] = &Ly.v;
        qmap_[Ly.o.name] = &Ly.o;
        Ly.q_norm = bindw(a + "q_norm.weight");
        Ly.k_norm = bindw(a + "k_norm.weight");
        size_t kv = (size_t)max_ctx_ * nkv_ * hd_ * 4;
        Ly.kc = [g.dev newBufferWithLength:kv options:MTLResourceStorageModePrivate];
        Ly.vc = [g.dev newBufferWithLength:kv options:MTLResourceStorageModePrivate];
    }
    return true;
}

bool Engine::open(const std::string& model_path_in, const std::string& metallib, const std::string& tok_dir, uint32_t max_ctx) {
    double t0 = now_seconds();
    std::string err;
    model_path = model_path_in;
    if (!g.init(metallib.empty() ? default_metallib_path() : metallib, err)) return fail(err), false;
    if (!m.open(model_path, g.dev, err)) return fail(err), false;
    // Map the weight windows into the GPU's address space now (part of open), instead of on first use
    // inside the first timed forward pass. ECQ_NO_RESIDENCY=1 disables it for comparison.
    if (!getenv("ECQ_NO_RESIDENCY")) {
        MTLResidencySetDescriptor* rd = [MTLResidencySetDescriptor new];
        rd.label = @"ectoquant weights";
        rd.initialCapacity = m.windows().size();
        NSError* rerr = nil;
        residency_ = [g.dev newResidencySetWithDescriptor:rd error:&rerr];
        if (!residency_) return fail(std::string("residency set: ") + rerr.localizedDescription.UTF8String), false;
        for (id<MTLBuffer> w : m.windows()) [residency_ addAllocation:w];
        [residency_ commit];
        [residency_ requestResidency];
        [g.queue addResidencySet:residency_];
    }
    NSDictionary* tc = m.manifest()[@"text_config"];
    L_ = [tc[@"num_hidden_layers"] unsignedIntValue];
    D_ = [tc[@"hidden_size"] unsignedIntValue];
    I_ = [tc[@"intermediate_size"] unsignedIntValue];
    V_ = [tc[@"vocab_size"] unsignedIntValue];
    nh_ = [tc[@"num_attention_heads"] unsignedIntValue];
    nkv_ = [tc[@"num_key_value_heads"] unsignedIntValue];
    hd_ = [tc[@"head_dim"] unsignedIntValue];
    rot_ = hd_ / 4;  // partial_rotary_factor 0.25 (Qwen3.5 text config)
    eps_ = [tc[@"rms_norm_eps"] floatValue];
    lk_ = [tc[@"linear_num_key_heads"] unsignedIntValue];
    lv_ = [tc[@"linear_num_value_heads"] unsignedIntValue];
    dk_ = [tc[@"linear_key_head_dim"] unsignedIntValue];
    dv_ = [tc[@"linear_value_head_dim"] unsignedIntValue];
    conv_k_ = [tc[@"linear_conv_kernel_dim"] unsignedIntValue];
    conv_dim_ = 2 * lk_ * dk_ + lv_ * dv_;
    max_ctx_ = max_ctx;
    if (hd_ > 512 || dk_ > 256 || dv_ > 1024 || conv_k_ > 8 || lv_ % lk_ || nh_ % nkv_) return fail("unsupported geometry"), false;

    std::string tdir = tok_dir;
    if (tdir.empty()) tdir = model_path.substr(0, model_path.find_last_of('/') + 1);
    if (!tdir.empty() && tdir.back() != '/') tdir += "/";
    if (!verify_sidecars(m.manifest(), tdir, err)) return fail(err), false;
    if (!tok.load(tdir + "tokenizer.json", err)) return fail(err), false;
    for (id eos in [tc[@"eos_token_id"] isKindOfClass:[NSArray class]] ? (NSArray*)tc[@"eos_token_id"]
                                                                          : (tc[@"eos_token_id"] ? @[tc[@"eos_token_id"]] : @[]))
        stops.insert([eos intValue]);
    for (const char* t : {"<|im_end|>", "<|endoftext|>"})
        if (tok.id_of(t) >= 0) stops.insert(tok.id_of(t));
    if (stops.empty()) return fail("no stop ids: the model has no eos id and the tokenizer has no <|im_end|>"), false;

    NSArray* types = tc[@"layer_types"];
    layers_.resize(L_);
    for (uint32_t i = 0; i < L_; ++i) {
        layers_[i].linear = [types[i] isEqualToString:@"linear_attention"];
        if (!load_layer((int)i, err)) return fail(err), false;
    }
    if (!resolve_qlinear(m, g, "lm_head", lm_head_, err)) return fail(err), false;
    NSDictionary* emb = m.module("model.embed_tokens");
    embed_q_ = bindw([emb[@"weight_q"] UTF8String]);
    embed_s_ = bindw([emb[@"weight_scale"] UTF8String]);
    final_norm_ = bindw("model.norm.weight");

    auto shared = [&](size_t bytes) { return [g.dev newBufferWithLength:std::max<size_t>(bytes, 16) options:MTLResourceStorageModeShared]; };
    const size_t C = chunk_;
    ids_ = shared(C * 4);
    h_ = shared(C * D_ * 4);
    xn_ = shared(C * D_ * 4);
    size_t big = std::max({(size_t)I_, (size_t)conv_dim_, (size_t)nh_ * hd_ * 2});
    big1_ = shared(C * big * 4);
    big2_ = shared(C * big * 4);
    conv_out_ = shared(C * conv_dim_ * 4);
    core_ = shared(C * std::max<size_t>(lv_ * dv_, nh_ * hd_) * 4);
    core2_ = shared(C * lv_ * dv_ * 4);
    ab_ = shared(C * 2 * lv_ * 4);
    qbuf_ = shared(C * nh_ * hd_ * 4);
    kx_ = shared(C * nkv_ * hd_ * 4);
    vx_ = shared(C * nkv_ * hd_ * 4);
    scores_ = [g.dev newBufferWithLength:(size_t)nh_ * C * max_ctx_ * 4 options:MTLResourceStorageModePrivate];
    logits_ = shared(C * (size_t)V_ * 4);
    scratch_.ensure(g.dev, C, std::max<uint32_t>(I_, lv_ * dv_));
    std::vector<float> inv(rot_ / 2);
    const double theta = 10000000.0;
    for (uint32_t i = 0; i < rot_ / 2; ++i) inv[i] = (float)(1.0 / std::pow(theta, (double)(2 * i) / rot_));
    inv_freq_ = [g.dev newBufferWithBytes:inv.data() length:inv.size() * 4 options:MTLResourceStorageModeShared];
    reset();
    open_seconds = now_seconds() - t0;
    return true;
}

void Engine::reset() {
    pos_ = 0;
    mpos_ = 0;
    for (auto& Ly : layers_) {
        if (Ly.linear) {
            memset(Ly.conv_state.contents, 0, Ly.conv_state.length);
            memset(Ly.rec_state.contents, 0, Ly.rec_state.length);
        }
    }
}

bool Engine::parse_cartridge(const std::string& path, LoadedCartridge& out) {
    NSData* d = [NSData dataWithContentsOfFile:[NSString stringWithUTF8String:path.c_str()]];
    if (!d || d.length < 128) return fail("cannot read cartridge " + path), false;
    const uint8_t* b = (const uint8_t*)d.bytes;
    if (memcmp(b, "ECPL", 4) != 0) return fail("not an ECPL file: " + path), false;
    uint16_t vmaj;
    uint32_t flags, count, crc, hcrc;
    uint64_t slen, rlen, plen;
    memcpy(&vmaj, b + 4, 2);
    memcpy(&flags, b + 8, 4);
    memcpy(&count, b + 12, 4);
    memcpy(&slen, b + 16, 8);
    memcpy(&rlen, b + 24, 8);
    memcpy(&crc, b + 64, 4);
    memcpy(&plen, b + 72, 8);
    memcpy(&hcrc, b + 112, 4);
    if (vmaj != 1) return fail("unsupported ECPL major version"), false;
    if (crc32(0, b, 112) != hcrc) return fail("ECPL header CRC-32 mismatch"), false;
    if (128 + slen + plen != d.length) return fail("ECPL size mismatch"), false;
    if (crc32(0, b + 128, (uInt)slen) != crc) return fail("ECPL payload CRC-32 mismatch"), false;
    static const char* hx = "0123456789abcdef";
    std::string fp;
    for (int i = 0; i < 32; ++i) { fp.push_back(hx[b[32 + i] >> 4]); fp.push_back(hx[b[32 + i] & 15]); }
    if (fp != m.fingerprint_hex) return fail("ECPL base fingerprint does not match the loaded model"), false;
    std::vector<uint8_t> raw(rlen);
    if (flags & 1) {
        uLongf n = (uLongf)rlen;
        if (uncompress(raw.data(), &n, b + 128, (uLong)slen) != Z_OK || n != rlen) return fail("ECPL zlib payload invalid"), false;
    } else {
        if (slen != rlen) return fail("ECPL stored/raw size mismatch"), false;
        memcpy(raw.data(), b + 128, rlen);
    }
    uint8_t sha[32];
    CC_SHA256(raw.data(), (CC_LONG)raw.size(), sha);
    if (memcmp(sha, b + 80, 32) != 0) return fail("ECPL raw payload SHA-256 mismatch"), false;
    size_t off = 0;
    auto rd = [&](void* dst, size_t n) -> bool {
        if (off + n > raw.size()) return false;
        memcpy(dst, raw.data() + off, n);
        off += n;
        return true;
    };
    uint32_t pc;
    if (!rd(&pc, 4) || pc != count) return fail("ECPL plate count mismatch"), false;
    out.path = path;
    out.plates.clear();
    for (uint32_t i = 0; i < pc; ++i) {
        uint16_t nl;
        uint8_t S;
        if (!rd(&nl, 2)) return fail("ECPL truncated"), false;
        std::string name(nl, '\0');
        if (!rd(name.data(), nl) || !rd(&S, 1)) return fail("ECPL truncated"), false;
        std::vector<uint32_t> strides(S);
        uint32_t half;
        float scale;
        if (!rd(strides.data(), 4 * S) || !rd(&half, 4) || !rd(&scale, 4)) return fail("ECPL truncated"), false;
        if (off + (size_t)S * half > raw.size()) return fail("ECPL truncated"), false;
        const int8_t* q = (const int8_t*)(raw.data() + off);
        off += (size_t)S * half;
        auto it = qmap_.find(name);
        if (it == qmap_.end() || !it->second->has_plate) return fail("ECPL plate for unknown module " + name), false;
        const QLinear& ql = *it->second;
        if (strides != ql.strides || half != ql.in / 2) return fail("ECPL plate geometry mismatch for " + name), false;
        CartridgePlate& cp = out.plates[name];
        cp.delta.resize((size_t)S * half);
        for (size_t k = 0; k < cp.delta.size(); ++k) cp.delta[k] = (float)q[k] * scale;
    }
    return true;
}

// Rebuild every module's rotation from the cartridge stack. One cartridge gives theta = base + delta (the module's
// own stages). Several are applied in order, R_n(...R_2(R_1(x))): cartridge k's stages run on the output of
// cartridge k - 1's, and where the base angles are nonzero the base stages are undone in between (reversed order,
// negated angles), so each cartridge acts as the rotation it was trained as. The base weights are never written.
bool Engine::apply_cartridges() {
    for (auto& kv : qmap_) {
        QLinear& ql = *kv.second;
        if (!ql.has_plate) continue;
        std::vector<const CartridgePlate*> stack;
        for (const LoadedCartridge& c : cartridges_) {
            auto it = c.plates.find(kv.first);
            if (it != c.plates.end()) stack.push_back(&it->second);
        }
        if (stack.empty()) {
            ql.theta_override = nil;
            ql.override_strides.clear();
            ql.plate_active = ql.base_active;
            continue;
        }
        const size_t S = ql.strides.size(), half = ql.in / 2;
        const float* base = (const float*)(m.host([m.module(kv.first)[@"phase_theta"] UTF8String]));
        std::vector<float> th;
        std::vector<uint32_t> st;
        for (size_t c = 0; c < stack.size(); ++c) {
            if (c > 0 && ql.base_active) {
                for (size_t s = S; s-- > 0;) {
                    st.push_back(ql.strides[s]);
                    for (size_t k = 0; k < half; ++k) th.push_back(-base[s * half + k]);
                }
            }
            const std::vector<float>& dl = stack[c]->delta;
            for (size_t s = 0; s < S; ++s) {
                st.push_back(ql.strides[s]);
                for (size_t k = 0; k < half; ++k) th.push_back(base[s * half + k] + dl[s * half + k]);
            }
        }
        if (st.size() > kMaxRotStages) {
            fail("too many stacked cartridge stages for " + kv.first + " (" + std::to_string(st.size()) + ", at most " +
                 std::to_string(kMaxRotStages) + ")");
            return false;
        }
        bool active = false;
        for (float v : th) active |= v != 0.0f;
        ql.theta_override = [g.dev newBufferWithBytes:th.data() length:th.size() * 4 options:MTLResourceStorageModeShared];
        ql.override_strides = st;
        ql.plate_active = active;
    }
    cartridge.clear();
    for (const LoadedCartridge& c : cartridges_) cartridge += (cartridge.empty() ? "" : " + ") + c.path;
    if (cartridge.empty()) cartridge = "none";
    return true;
}

long Engine::add_cartridge(const std::string& path) {
    LoadedCartridge c;
    if (!parse_cartridge(path, c)) return -1;
    cartridges_.push_back(std::move(c));
    if (!apply_cartridges()) {
        cartridges_.pop_back();
        apply_cartridges();
        return -1;
    }
    reset();
    return (long)cartridges_.back().plates.size();
}

long Engine::load_cartridge(const std::string& path) {
    LoadedCartridge c;
    if (!parse_cartridge(path, c)) return -1;
    std::vector<LoadedCartridge> old;
    old.swap(cartridges_);
    cartridges_.push_back(std::move(c));
    if (!apply_cartridges()) {
        cartridges_.swap(old);
        apply_cartridges();
        return -1;
    }
    reset();
    return (long)cartridges_.back().plates.size();
}

long Engine::clear_cartridges() {
    cartridges_.clear();
    apply_cartridges();
    reset();
    return 0;
}

void Engine::rmsnorm(id<MTLComputeCommandEncoder> e, id<MTLBuffer> x, NSUInteger xo, const BufRef& w, id<MTLBuffer> out,
                     uint32_t rows, uint32_t dim, uint32_t in_stride, uint32_t out_stride, bool plus_one, NSUInteger oo) {
    NormParams p{dim, in_stride, out_stride, plus_one ? 1u : 0u, eps_, 0};
    [e setComputePipelineState:g.pipe("ecq_rmsnorm")];
    [e setBuffer:x offset:xo atIndex:0];
    [e setBuffer:w.buf offset:w.off atIndex:1];
    [e setBuffer:out offset:oo atIndex:2];
    [e setBytes:&p length:sizeof p atIndex:3];
    [e dispatchThreadgroups:MTLSizeMake(rows, 1, 1) threadsPerThreadgroup:MTLSizeMake(std::min<uint32_t>(dim, 1024), 1, 1)];
}

void Engine::copy_buf(id<MTLComputeCommandEncoder> e, id<MTLBuffer> src, id<MTLBuffer> dst) {
    const uint32_t n = (uint32_t)(src.length / 16);
    [e setComputePipelineState:g.pipe("ecq_copy4")];
    [e setBuffer:src offset:0 atIndex:0];
    [e setBuffer:dst offset:0 atIndex:1];
    [e setBytes:&n length:4 atIndex:2];
    [e dispatchThreads:MTLSizeMake(n, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

long Engine::load_mtp(const std::string& path) {
    std::string err;
    if (mtp_) return fail("an MTP head is already loaded");
    if (!mtp_m_.open(path, g.dev, err)) return fail("MTP head: " + err);
    NSDictionary* man = mtp_m_.manifest();
    if (![man[@"format"] isEqual:@"ecqf-mtp-head"]) return fail("not an EctoQuant MTP head file (format ecqf-mtp-head)");
    NSString* parent = man[@"ecqf"][@"parent_base_fingerprint"];
    if (![parent isKindOfClass:[NSString class]] || std::string(parent.UTF8String) != m.fingerprint_hex)
        return fail("MTP head was built for a different model (parent fingerprint does not match the loaded model)");
    struct { const char* n; QLinear* q; uint32_t out, in; } lin[] = {
        {"mtp.fc", &m_fc_, D_, 2 * D_},
        {"mtp.layers.0.self_attn.q_proj", &m_q_, 2 * nh_ * hd_, D_},
        {"mtp.layers.0.self_attn.k_proj", &m_k_, nkv_ * hd_, D_},
        {"mtp.layers.0.self_attn.v_proj", &m_v_, nkv_ * hd_, D_},
        {"mtp.layers.0.self_attn.o_proj", &m_o_, D_, nh_ * hd_},
        {"mtp.layers.0.mlp.gate_proj", &m_gate_, I_, D_},
        {"mtp.layers.0.mlp.up_proj", &m_up_, I_, D_},
        {"mtp.layers.0.mlp.down_proj", &m_down_, D_, I_}};
    for (auto& l : lin) {
        if (!resolve_qlinear(mtp_m_, g, l.n, *l.q, err)) return fail("MTP head: " + err);
        if (l.q->out != l.out || l.q->in != l.in) return fail(std::string("MTP head: shape mismatch for ") + l.n);
        if (l.q->plate_active) return fail(std::string("MTP head: unexpected rotation plate on ") + l.n);
    }
    try {
        m_pre_e_ = mtp_m_.bind("mtp.pre_fc_norm_embedding.weight");
        m_pre_h_ = mtp_m_.bind("mtp.pre_fc_norm_hidden.weight");
        m_in_ln_ = mtp_m_.bind("mtp.layers.0.input_layernorm.weight");
        m_post_ln_ = mtp_m_.bind("mtp.layers.0.post_attention_layernorm.weight");
        m_qn_ = mtp_m_.bind("mtp.layers.0.self_attn.q_norm.weight");
        m_kn_ = mtp_m_.bind("mtp.layers.0.self_attn.k_norm.weight");
        m_norm_ = mtp_m_.bind("mtp.norm.weight");
    } catch (const std::exception& ex) {
        return fail(std::string("MTP head: ") + ex.what());
    }
    auto shared = [&](size_t bytes) { return [g.dev newBufferWithLength:std::max<size_t>(bytes, 16) options:MTLResourceStorageModeShared]; };
    const size_t C = chunk_;
    const size_t kv = (size_t)max_ctx_ * nkv_ * hd_ * 4;
    m_kc_ = [g.dev newBufferWithLength:kv options:MTLResourceStorageModePrivate];
    m_vc_ = [g.dev newBufferWithLength:kv options:MTLResourceStorageModePrivate];
    m_h_ = shared(C * D_ * 4);
    m_cat_ = shared(C * 2 * D_ * 4);
    m_ids_ = shared(C * 4);
    m_logits_ = shared((size_t)V_ * 4);
    scratch_.ensure(g.dev, C, 2 * D_);
    for (auto& Ly : layers_) {
        if (!Ly.linear) continue;
        Ly.conv_snap = shared(Ly.conv_state.length);  // shared: after a rollback swap it is the live state, which reset() clears
        Ly.rec_snap = shared(Ly.rec_state.length);
    }
    if (residency_) {
        for (id<MTLBuffer> w : mtp_m_.windows()) [residency_ addAllocation:w];
        [residency_ commit];
        [residency_ requestResidency];
    }
    mtp_ = true;
    mtp_path = path;
    return 8;
}

void Engine::dense(id<MTLComputeCommandEncoder> e, const BufRef& w, uint32_t out, uint32_t in, id<MTLBuffer> x,
                   id<MTLBuffer> y, uint32_t T, uint32_t y_stride, uint32_t y_off) {
    DenseParams p{out, in, y_stride, y_off};
    [e setComputePipelineState:g.pipe("ecq_dense_bf16")];
    [e setBuffer:w.buf offset:w.off atIndex:0];
    [e setBuffer:x offset:0 atIndex:1];
    [e setBuffer:y offset:0 atIndex:2];
    [e setBytes:&p length:sizeof p atIndex:3];
    [e dispatchThreadgroups:MTLSizeMake((out + 7) / 8, T, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

void Engine::forward(const uint32_t* ids, uint32_t T, bool all_logits, bool verify) {
    if (T > chunk_) throw std::runtime_error("chunk too large");
    if (pos_ + T > max_ctx_) throw std::runtime_error("context length exceeded (max_ctx)");
    if (verify && (T < 2 || T > 4 || !all_logits || !mtp_)) throw std::runtime_error("verify needs 2 to 4 rows, all logits and an MTP head");
    verify_ = verify;
    struct VerifyOff { Engine* e; ~VerifyOff() { e->verify_ = false; } } verify_off{this};
    memcpy(ids_.contents, ids, T * 4);
    id<MTLCommandBuffer> cb = [g.queue commandBuffer];
    id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
    // ECQ_PROFILE=1: split the pass into one command buffer per section and sum GPU time per label (slow; diagnostics only).
    static const bool profile = getenv("ECQ_PROFILE") != nullptr;
    auto mark = [&](const char* label) {
        if (!profile) return;
        [e endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        prof_[label] += cb.GPUEndTime - cb.GPUStartTime;
        cb = [g.queue commandBuffer];
        e = [cb computeCommandEncoder];
    };

    [e setComputePipelineState:g.pipe("ecq_embed")];
    [e setBuffer:ids_ offset:0 atIndex:0];
    [e setBuffer:embed_q_.buf offset:embed_q_.off atIndex:1];
    [e setBuffer:embed_s_.buf offset:embed_s_.off atIndex:2];
    [e setBuffer:h_ offset:0 atIndex:3];
    [e setBytes:&D_ length:4 atIndex:4];
    [e dispatchThreads:MTLSizeMake(D_, T, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    mark("embed");

    for (uint32_t li = 0; li < L_; ++li) {
        Layer& Ly = layers_[li];
        rmsnorm(e, h_, 0, Ly.in_ln, xn_, T, D_, D_, D_, true);
        mark("norm");
        if (Ly.linear) {
            qlin(e, Ly.qkv, xn_, 0, big1_, 0, T, false);
            qlin(e, Ly.z, xn_, 0, big2_, 0, T, false);
            mark("qlinear");
            dense(e, Ly.wa, lv_, D_, xn_, ab_, T, 2 * lv_, 0);
            dense(e, Ly.wb, lv_, D_, xn_, ab_, T, 2 * lv_, lv_);
            mark("dense_bf16");
            if (verify) {
                // One row at a time with the decode kernels (T = 1), so each row matches a decode step exactly;
                // the state before the last row is copied for rollback_last().
                for (uint32_t r = 0; r < T; ++r) {
                    if (r == T - 1) {
                        copy_buf(e, Ly.conv_state, Ly.conv_snap);
                        copy_buf(e, Ly.rec_state, Ly.rec_snap);
                    }
                    uint32_t cp1[4] = {conv_dim_, 1, conv_k_, 0};
                    [e setComputePipelineState:g.pipe("ecq_conv_silu")];
                    [e setBuffer:big1_ offset:(NSUInteger)r * conv_dim_ * 4 atIndex:0];
                    [e setBuffer:Ly.conv_state offset:0 atIndex:1];
                    [e setBuffer:Ly.conv_w.buf offset:Ly.conv_w.off atIndex:2];
                    [e setBuffer:conv_out_ offset:(NSUInteger)r * conv_dim_ * 4 atIndex:3];
                    [e setBytes:cp1 length:sizeof cp1 atIndex:4];
                    [e dispatchThreads:MTLSizeMake(conv_dim_, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    DeltaParams dp1{1, lk_, lv_, dk_, dv_, conv_dim_, 2 * lv_};
                    [e setComputePipelineState:g.pipe("ecq_deltanet")];
                    [e setBuffer:conv_out_ offset:(NSUInteger)r * conv_dim_ * 4 atIndex:0];
                    [e setBuffer:ab_ offset:(NSUInteger)r * 2 * lv_ * 4 atIndex:1];
                    [e setBuffer:Ly.A_log.buf offset:Ly.A_log.off atIndex:2];
                    [e setBuffer:Ly.dt_bias.buf offset:Ly.dt_bias.off atIndex:3];
                    [e setBuffer:Ly.rec_state offset:0 atIndex:4];
                    [e setBuffer:core_ offset:(NSUInteger)r * lv_ * dv_ * 4 atIndex:5];
                    [e setBytes:&dp1 length:sizeof dp1 atIndex:6];
                    [e dispatchThreadgroups:MTLSizeMake(lv_, 1, 1) threadsPerThreadgroup:MTLSizeMake(std::max(dv_, dk_), 1, 1)];
                }
            } else {
            uint32_t cp[4] = {conv_dim_, T, conv_k_, 0};
            [e setComputePipelineState:g.pipe("ecq_conv_silu")];
            [e setBuffer:big1_ offset:0 atIndex:0];
            [e setBuffer:Ly.conv_state offset:0 atIndex:1];
            [e setBuffer:Ly.conv_w.buf offset:Ly.conv_w.off atIndex:2];
            [e setBuffer:conv_out_ offset:0 atIndex:3];
            [e setBytes:cp length:sizeof cp atIndex:4];
            [e dispatchThreads:MTLSizeMake(conv_dim_, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            mark("conv");
            DeltaParams dp{T, lk_, lv_, dk_, dv_, conv_dim_, 2 * lv_};
            const bool fast_dn = fast_prefill && T > 1 && dk_ == 128 && dv_ % 32 == 0;
            [e setComputePipelineState:g.pipe(fast_dn ? "ecq_deltanet_fast" : "ecq_deltanet")];
            [e setBuffer:conv_out_ offset:0 atIndex:0];
            [e setBuffer:ab_ offset:0 atIndex:1];
            [e setBuffer:Ly.A_log.buf offset:Ly.A_log.off atIndex:2];
            [e setBuffer:Ly.dt_bias.buf offset:Ly.dt_bias.off atIndex:3];
            [e setBuffer:Ly.rec_state offset:0 atIndex:4];
            [e setBuffer:core_ offset:0 atIndex:5];
            [e setBytes:&dp length:sizeof dp atIndex:6];
            if (fast_dn)
                [e dispatchThreadgroups:MTLSizeMake(lv_, dv_ / 32, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            else
                [e dispatchThreadgroups:MTLSizeMake(lv_, 1, 1) threadsPerThreadgroup:MTLSizeMake(std::max(dv_, dk_), 1, 1)];
            }
            mark("deltanet");
            NormParams np{dv_, dv_, dv_, 0, eps_, 0};
            [e setComputePipelineState:g.pipe("ecq_rmsnorm_gated")];
            [e setBuffer:core_ offset:0 atIndex:0];
            [e setBuffer:Ly.norm_w.buf offset:Ly.norm_w.off atIndex:1];
            [e setBuffer:big2_ offset:0 atIndex:2];
            [e setBuffer:core2_ offset:0 atIndex:3];
            [e setBytes:&np length:sizeof np atIndex:4];
            [e dispatchThreadgroups:MTLSizeMake(T * lv_, 1, 1) threadsPerThreadgroup:MTLSizeMake(dv_, 1, 1)];
            mark("norm");
            qlin(e, Ly.out, core2_, 0, h_, 0, T, true);
            mark("qlinear");
        } else {
            qlin(e, Ly.q, xn_, 0, big1_, 0, T, false);
            qlin(e, Ly.k, xn_, 0, kx_, 0, T, false);
            qlin(e, Ly.v, xn_, 0, vx_, 0, T, false);
            mark("qlinear");
            AttnPrepParams ap{T, pos_, nh_, nkv_, hd_, rot_, max_ctx_, eps_, 0};
            [e setComputePipelineState:g.pipe("ecq_attn_prep")];
            [e setBuffer:big1_ offset:0 atIndex:0];
            [e setBuffer:kx_ offset:0 atIndex:1];
            [e setBuffer:vx_ offset:0 atIndex:2];
            [e setBuffer:Ly.q_norm.buf offset:Ly.q_norm.off atIndex:3];
            [e setBuffer:Ly.k_norm.buf offset:Ly.k_norm.off atIndex:4];
            [e setBuffer:inv_freq_ offset:0 atIndex:5];
            [e setBuffer:qbuf_ offset:0 atIndex:6];
            [e setBuffer:Ly.kc offset:0 atIndex:7];
            [e setBuffer:Ly.vc offset:0 atIndex:8];
            [e setBytes:&ap length:sizeof ap atIndex:9];
            [e dispatchThreadgroups:MTLSizeMake(nh_ + 2 * nkv_, T, 1) threadsPerThreadgroup:MTLSizeMake(hd_, 1, 1)];
            mark("attention");
            [e setComputePipelineState:g.pipe("ecq_attention")];
            [e setBuffer:qbuf_ offset:0 atIndex:0];
            [e setBuffer:Ly.kc offset:0 atIndex:1];
            [e setBuffer:Ly.vc offset:0 atIndex:2];
            [e setBuffer:big1_ offset:0 atIndex:3];
            [e setBuffer:scores_ offset:0 atIndex:4];
            [e setBuffer:core_ offset:0 atIndex:5];
            [e setBytes:&ap length:sizeof ap atIndex:6];
            [e dispatchThreadgroups:MTLSizeMake(nh_, T, 1) threadsPerThreadgroup:MTLSizeMake(hd_, 1, 1)];
            mark("attention");
            qlin(e, Ly.o, core_, 0, h_, 0, T, true);
            mark("qlinear");
        }
        rmsnorm(e, h_, 0, Ly.post_ln, xn_, T, D_, D_, D_, true);
        mark("norm");
        qlin(e, Ly.gate, xn_, 0, big1_, 0, T, false);
        qlin(e, Ly.up, xn_, 0, big2_, 0, T, false);
        mark("qlinear");
        uint32_t n = T * I_;
        [e setComputePipelineState:g.pipe("ecq_swiglu")];
        [e setBuffer:big1_ offset:0 atIndex:0];
        [e setBuffer:big2_ offset:0 atIndex:1];
        [e setBytes:&n length:4 atIndex:2];
        [e dispatchThreads:MTLSizeMake(n, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        mark("swiglu");
        qlin(e, Ly.down, big1_, 0, h_, 0, T, true);
        mark("qlinear");
    }
    const uint32_t rows = all_logits ? T : 1;
    const NSUInteger first = all_logits ? 0 : (NSUInteger)(T - 1) * D_ * 4;
    rmsnorm(e, h_, first, final_norm_, xn_, rows, D_, D_, D_, true);
    qlin(e, lm_head_, xn_, 0, logits_, 0, rows, false);
    mark("lm_head");
    [e endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    if (cb.error) throw std::runtime_error(std::string("GPU error: ") + cb.error.description.UTF8String);
    pos_ += T;
}

void Engine::rollback_last() {
    if (pos_ == 0) throw std::runtime_error("nothing to roll back");
    for (auto& Ly : layers_) {
        if (!Ly.linear) continue;
        std::swap(Ly.conv_state, Ly.conv_snap);
        std::swap(Ly.rec_state, Ly.rec_snap);
    }
    pos_ -= 1;  // the attention KV entry of the dropped row is overwritten by the next token
}

void Engine::mtp_forward(const uint32_t* next_ids, uint32_t T, uint32_t h_row0, bool want_logits) {
    if (!mtp_ || T == 0 || T > chunk_) throw std::runtime_error("mtp_forward: bad call");
    if (mpos_ + T > max_ctx_) throw std::runtime_error("context length exceeded (max_ctx) in the MTP head");
    memcpy(m_ids_.contents, next_ids, T * 4);
    verify_ = T >= 2 && T <= 4;  // multi-row decode matvec for short calls (speed only; the head's numerics are not checked)
    struct VerifyOff { Engine* e; ~VerifyOff() { e->verify_ = false; } } verify_off{this};
    id<MTLCommandBuffer> cb = [g.queue commandBuffer];
    id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
    [e setComputePipelineState:g.pipe("ecq_embed")];
    [e setBuffer:m_ids_ offset:0 atIndex:0];
    [e setBuffer:embed_q_.buf offset:embed_q_.off atIndex:1];
    [e setBuffer:embed_s_.buf offset:embed_s_.off atIndex:2];
    [e setBuffer:xn_ offset:0 atIndex:3];
    [e setBytes:&D_ length:4 atIndex:4];
    [e dispatchThreads:MTLSizeMake(D_, T, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    // fc input: [rms1p(embed(next), pre_fc_norm_embedding) | rms1p(rms1p(h, model.norm), pre_fc_norm_hidden)]
    rmsnorm(e, xn_, 0, m_pre_e_, m_cat_, T, D_, D_, 2 * D_, true, 0);
    rmsnorm(e, h_, (NSUInteger)h_row0 * D_ * 4, final_norm_, big2_, T, D_, D_, D_, true);
    rmsnorm(e, big2_, 0, m_pre_h_, m_cat_, T, D_, D_, 2 * D_, true, (NSUInteger)D_ * 4);
    qlin(e, m_fc_, m_cat_, 0, m_h_, 0, T, false);
    // one gated full-attention decoder layer with its own KV cache; rotary position = head row + 1
    rmsnorm(e, m_h_, 0, m_in_ln_, xn_, T, D_, D_, D_, true);
    qlin(e, m_q_, xn_, 0, big1_, 0, T, false);
    qlin(e, m_k_, xn_, 0, kx_, 0, T, false);
    qlin(e, m_v_, xn_, 0, vx_, 0, T, false);
    AttnPrepParams ap{T, mpos_, nh_, nkv_, hd_, rot_, max_ctx_, eps_, 1};
    [e setComputePipelineState:g.pipe("ecq_attn_prep")];
    [e setBuffer:big1_ offset:0 atIndex:0];
    [e setBuffer:kx_ offset:0 atIndex:1];
    [e setBuffer:vx_ offset:0 atIndex:2];
    [e setBuffer:m_qn_.buf offset:m_qn_.off atIndex:3];
    [e setBuffer:m_kn_.buf offset:m_kn_.off atIndex:4];
    [e setBuffer:inv_freq_ offset:0 atIndex:5];
    [e setBuffer:qbuf_ offset:0 atIndex:6];
    [e setBuffer:m_kc_ offset:0 atIndex:7];
    [e setBuffer:m_vc_ offset:0 atIndex:8];
    [e setBytes:&ap length:sizeof ap atIndex:9];
    [e dispatchThreadgroups:MTLSizeMake(nh_ + 2 * nkv_, T, 1) threadsPerThreadgroup:MTLSizeMake(hd_, 1, 1)];
    [e setComputePipelineState:g.pipe("ecq_attention")];
    [e setBuffer:qbuf_ offset:0 atIndex:0];
    [e setBuffer:m_kc_ offset:0 atIndex:1];
    [e setBuffer:m_vc_ offset:0 atIndex:2];
    [e setBuffer:big1_ offset:0 atIndex:3];
    [e setBuffer:scores_ offset:0 atIndex:4];
    [e setBuffer:core_ offset:0 atIndex:5];
    [e setBytes:&ap length:sizeof ap atIndex:6];
    [e dispatchThreadgroups:MTLSizeMake(nh_, T, 1) threadsPerThreadgroup:MTLSizeMake(hd_, 1, 1)];
    qlin(e, m_o_, core_, 0, m_h_, 0, T, true);
    rmsnorm(e, m_h_, 0, m_post_ln_, xn_, T, D_, D_, D_, true);
    qlin(e, m_gate_, xn_, 0, big1_, 0, T, false);
    qlin(e, m_up_, xn_, 0, big2_, 0, T, false);
    uint32_t n = T * I_;
    [e setComputePipelineState:g.pipe("ecq_swiglu")];
    [e setBuffer:big1_ offset:0 atIndex:0];
    [e setBuffer:big2_ offset:0 atIndex:1];
    [e setBytes:&n length:4 atIndex:2];
    [e dispatchThreads:MTLSizeMake(n, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    qlin(e, m_down_, big1_, 0, m_h_, 0, T, true);
    if (want_logits) {
        verify_ = false;
        rmsnorm(e, m_h_, (NSUInteger)(T - 1) * D_ * 4, m_norm_, xn_, 1, D_, D_, D_, true);
        qlin(e, lm_head_, xn_, 0, m_logits_, 0, 1, false);
    }
    [e endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    if (cb.error) throw std::runtime_error(std::string("GPU error (MTP head): ") + cb.error.description.UTF8String);
    mpos_ += T;
}

uint32_t Engine::mtp_draft() const {
    const float* l = (const float*)m_logits_.contents;
    uint32_t best = 0;
    for (uint32_t i = 1; i < V_; ++i)
        if (l[i] > l[best]) best = i;
    return best;
}

long Engine::generate(const std::vector<uint32_t>& prompt, long max_new, bool echo, const std::string& out_json) {
    if (prompt.empty()) return fail("empty prompt");
    reset();
    std::vector<TopK> steps;
    const double t0 = now_seconds();
    for (size_t i = 0; i < prompt.size(); i += chunk_) {
        uint32_t n = (uint32_t)std::min<size_t>(chunk_, prompt.size() - i);
        forward(prompt.data() + i, n, false);
        if (mtp_) {
            // head rows for these positions: (h_j, embed(x_{j+1})); the last prompt row pairs with the first output token
            std::vector<uint32_t> nxt(prompt.begin() + i + 1, prompt.begin() + i + n);
            const bool last = i + n == prompt.size();
            if (last) nxt.push_back(topk10(logits(0), V_).v[0].first);
            else nxt.push_back(prompt[i + n]);
            mtp_forward(nxt.data(), n, 0, last);
        }
    }
    const double ttft = now_seconds() - t0;
    if (!prof_.empty()) {
        double tot = 0;
        for (auto& kv : prof_) tot += kv.second;
        for (auto& kv : prof_) fprintf(stderr, "[profile] prefill %-12s %8.2f ms  %5.1f %%\n", kv.first.c_str(), kv.second * 1e3, 100 * kv.second / tot);
        fprintf(stderr, "[profile] prefill total GPU %.2f ms (%zu tokens)\n", tot * 1e3, prompt.size());
        prof_.clear();
    }
    steps.push_back(topk10(logits(0), V_));
    const int32_t eos1 = tok.id_of("<|im_end|>"), eos2 = tok.id_of("<|endoftext|>");
    std::vector<uint32_t> out;
    std::string text;
    spec_drafts = spec_accepted = 0;
    mtp_seconds = 0;
    // Emit the token chosen by steps.back(); true when generation must stop (end token or max_new).
    auto emit = [&]() -> bool {
        uint32_t nxt = steps.back().v[0].first;
        out.push_back(nxt);
        std::string piece = tok.token_text(nxt);
        text += piece;
        if (echo) {
            fwrite(piece.data(), 1, piece.size(), stdout);
            fflush(stdout);
        }
        return (int32_t)nxt == eos1 || (int32_t)nxt == eos2 || (long)out.size() >= max_new;
    };
    if (getenv("ECQ_BENCH_QMV")) {
        // Diagnostic: GPU time of all main-model matvecs of one bit width, as a one-token decode (T = 1) and as a
        // verify call (T = 2), each a single command buffer; median of 9.
        for (uint32_t bits : {3u, 4u}) {
            std::vector<const QLinear*> qs;
            double bytes = 0;
            for (auto& kv : qmap_)
                if (kv.second->bits == bits) { qs.push_back(kv.second); bytes += (double)kv.second->out * kv.second->in * bits / 8; }
            for (uint32_t T : {1u, 2u}) {
                std::vector<double> ts;
                for (int it = 0; it < 9; ++it) {
                    id<MTLCommandBuffer> cb = [g.queue commandBuffer];
                    id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
                    verify_ = T > 1;
                    for (const QLinear* q : qs) qlin(e, *q, big2_, 0, big1_, 0, T, false);
                    verify_ = false;
                    [e endEncoding];
                    [cb commit];
                    [cb waitUntilCompleted];
                    ts.push_back(cb.GPUEndTime - cb.GPUStartTime);
                }
                std::sort(ts.begin(), ts.end());
                fprintf(stderr, "[bench] %u-bit matvecs (%zu, %.2f GiB), T=%u: %.2f ms, %.0f GB/s of weights\n", bits, qs.size(),
                        bytes / 1073741824.0, T, ts[4] * 1e3, bytes / ts[4] / 1e9);
            }
        }
    }
    if (const char* nb = getenv("ECQ_BENCH_VERIFY"); nb && mtp_) {
        // Diagnostic: median GPU wall time of a one-token decode step and of a two-row verify step (+ rollback).
        // Timing only: it advances the recurrent state, so text generated after it is not meaningful (use --max-tokens 1).
        const int n = std::max(3, atoi(nb));
        uint32_t x = steps.back().v[0].first;
        std::vector<double> t_dec, t_ver;
        for (int i = 0; i < n; ++i) {
            double a = now_seconds();
            forward(&x, 1, false);
            t_dec.push_back(now_seconds() - a);
            const uint32_t pair[2] = {x, x};
            a = now_seconds();
            forward(pair, 2, true, true);
            t_ver.push_back(now_seconds() - a);
            rollback_last();
            pos_ -= 1;  // keep the context length fixed across iterations (timing only: the recurrent state is not restored)
        }
        std::sort(t_dec.begin(), t_dec.end());
        std::sort(t_ver.begin(), t_ver.end());
        fprintf(stderr, "[bench] decode step %.2f ms, verify step (2 rows) %.2f ms, ratio %.3f (median of %d)\n",
                t_dec[n / 2] * 1e3, t_ver[n / 2] * 1e3, t_ver[n / 2] / t_dec[n / 2], n);
    }
    const double t1 = now_seconds();
    if (!mtp_) {
        while (!emit()) {
            uint32_t nxt = out.back();
            forward(&nxt, 1, false);
            steps.push_back(topk10(logits(0), V_));
        }
    } else {
        // Greedy speculative decoding with one drafted token per step. The main model scores [x, draft] in one
        // weight pass; row 0 gives the true next token. If it equals the draft, row 1 gives the token after it
        // (two tokens for one pass); otherwise the draft row is rolled back. Every emitted token is the main model's
        // own argmax computed with decode-identical arithmetic, so the output equals plain greedy decoding.
        bool done = emit();
        while (!done) {
            const uint32_t x = out.back();
            const uint32_t d = mtp_draft();
            const uint32_t pair[2] = {x, d};
            forward(pair, 2, true, true);
            ++spec_drafts;
            steps.push_back(topk10(logits(0), V_));
            const uint32_t y1 = steps.back().v[0].first;
            double tm = now_seconds();
            if (y1 == d) {
                ++spec_accepted;
                TopK k1 = topk10(logits(1), V_);
                if ((done = emit())) break;
                steps.push_back(k1);
                if ((done = emit())) break;
                const uint32_t rows[2] = {d, out.back()};
                tm = now_seconds();
                mtp_forward(rows, 2, 0, true);
            } else {
                rollback_last();
                if ((done = emit())) break;
                mtp_forward(&y1, 1, 0, true);
            }
            mtp_seconds += now_seconds() - tm;
        }
    }
    const double dec = now_seconds() - t1;
    if (!prof_.empty()) {
        double tot = 0;
        for (auto& kv : prof_) tot += kv.second;
        for (auto& kv : prof_) fprintf(stderr, "[profile] decode  %-12s %8.2f ms  %5.1f %%\n", kv.first.c_str(), kv.second * 1e3, 100 * kv.second / tot);
        fprintf(stderr, "[profile] decode total GPU %.2f ms (%zu tokens, %ld verify steps)\n", tot * 1e3, out.size(), spec_drafts);
        prof_.clear();
    }
    const size_t n_dec = out.size() > 1 ? out.size() - 1 : 0;
    last_tps = n_dec ? n_dec / dec : 0;
    last_rss = peak_rss_bytes() / 1073741824.0;
    if (echo) printf("\n");
    if (!out_json.empty()) {
        const double wres = m.resident_bytes() / 1073741824.0;
        std::ostringstream s;
        char buf[4096];
        snprintf(buf, sizeof buf,
                 "{\"runner\":\"ectoquant-native\",\"model\":\"%s\",\"ecpl\":\"%s\",\"prompt_tokens\":%zu,\"new_tokens\":%zu,"
                 "\"open_seconds\":%.4f,\"first_token_seconds\":%.4f,\"decode_seconds\":%.4f,\"decode_tok_per_s\":%.4f,"
                 "\"peak_rss_gib\":%.4f,\"phys_footprint_gib\":%.4f,\"weights_resident_gib\":%.4f,\"total_resident_gib\":%.4f,"
                 "\"fast_prefill\":%s,",
                 json_escape(model_path).c_str(), json_escape(cartridge).c_str(), prompt.size(), out.size(), open_seconds, ttft,
                 dec, last_tps, last_rss, phys_footprint_gib(), wres, wres + phys_footprint_gib(), fast_prefill ? "true" : "false");
        s << buf;
        snprintf(buf, sizeof buf, "\"mtp\":\"%s\",\"spec_drafts\":%ld,\"spec_accepted\":%ld,\"spec_acceptance\":%.6f,\"mtp_seconds\":%.4f,",
                 json_escape(mtp_path).c_str(), spec_drafts, spec_accepted, spec_drafts ? (double)spec_accepted / spec_drafts : 0.0,
                 mtp_seconds);
        s << buf << "\"prompt_ids\":[";
        for (size_t i = 0; i < prompt.size(); ++i) s << (i ? "," : "") << prompt[i];
        s << "],\"output_ids\":[";
        for (size_t i = 0; i < out.size(); ++i) s << (i ? "," : "") << out[i];
        s << "],\"text\":\"" << json_escape(text) << "\",\"steps\":[";
        for (size_t i = 0; i < steps.size(); ++i)
            s << (i ? "," : "") << "{\"pos\":" << (prompt.size() - 1 + i) << ",\"top10\":" << topk_json(steps[i]) << "}";
        s << "]}";
        [[NSString stringWithUTF8String:s.str().c_str()] writeToFile:[NSString stringWithUTF8String:out_json.c_str()]
                                                           atomically:YES encoding:NSUTF8StringEncoding error:nil];
    }
    return (long)out.size();
}

long Engine::prefill(const int32_t* ids, long n) {
    if (!ids || n < 1) return fail("ecq_prefill needs at least one id");
    for (long i = 0; i < n; ++i)
        if (ids[i] < 0 || (uint32_t)ids[i] >= V_) return fail("id " + std::to_string(ids[i]) + " is outside the vocabulary");
    if (pos_ + (uint64_t)n > max_ctx_) return fail("context length exceeded (max_ctx)");
    std::vector<uint32_t> u(ids, ids + n);
    for (long i = 0; i < n; i += chunk_) forward(u.data() + i, (uint32_t)std::min<long>(chunk_, n - i), false);
    last_rss = peak_rss_bytes() / 1073741824.0;
    return pos_;
}

long Engine::step(long id) {
    if (pos_ == 0) return fail("prefill before stepping");
    if (id < 0 || (uint64_t)id >= V_) return fail("id " + std::to_string(id) + " is outside the vocabulary");
    const uint32_t u = (uint32_t)id;
    forward(&u, 1, false);
    last_rss = peak_rss_bytes() / 1073741824.0;
    return pos_;
}

// Greedy (temperature <= 0): the largest logit, ties to the lower id. Otherwise the sampling of the CUDA library:
// temperature, then top_k (ids whose logit is at least the k-th largest), then top_p (the fewest most likely ids whose
// mass reaches top_p, the id that crosses included, ties to the lower id), then one draw from the rng.
long Engine::sample() {
    if (pos_ == 0) return fail("nothing to sample from: prefill first");
    const float* L = logits(0);
    uint32_t best = 0;
    for (uint32_t i = 1; i < V_; ++i)
        if (L[i] > L[best]) best = i;
    if (!std::isfinite(L[best])) return fail("logits are not finite");
    if (temperature <= 0.0) return (long)best;
    const float m = L[best], it = (float)(1.0 / temperature);
    std::vector<uint32_t> keep;
    if (top_k > 0 && (uint64_t)top_k < V_) {
        std::vector<float> c(L, L + V_);
        std::nth_element(c.begin(), c.begin() + (top_k - 1), c.end(), std::greater<float>());
        const float thr = c[top_k - 1];
        for (uint32_t i = 0; i < V_; ++i)
            if (L[i] >= thr) keep.push_back(i);
    } else {
        keep.resize(V_);
        for (uint32_t i = 0; i < V_; ++i) keep[i] = i;
    }
    std::vector<float> w(V_, 0.0f);
    double Z = 0.0;
    for (uint32_t i : keep) Z += (w[i] = std::exp((L[i] - m) * it));
    if (!(Z > 0.0)) return fail("no token has a positive probability");
    double mass = Z;
    if (top_p > 0.0 && top_p < 1.0) {
        std::sort(keep.begin(), keep.end(), [&](uint32_t a, uint32_t b) { return w[a] != w[b] ? w[a] > w[b] : a < b; });
        const double target = top_p * Z;
        double cum = 0.0;
        size_t k = 0;
        while (k < keep.size()) {
            cum += w[keep[k++]];
            if (cum >= target) break;
        }
        keep.resize(k);
        mass = cum;
    }
    double u = rng.uniform() * mass;
    for (uint32_t i : keep) {
        u -= w[i];
        if (u < 0.0) return (long)i;
    }
    return (long)keep.back();
}

long Engine::score(const std::vector<uint32_t>& ids, const std::string& out_json) {
    if (ids.empty()) return fail("empty id list");
    reset();
    std::ostringstream s;
    s << "{\"runner\":\"ectoquant-native\",\"ids\":[";
    for (size_t i = 0; i < ids.size(); ++i) s << (i ? "," : "") << ids[i];
    s << "],\"top10\":[";
    std::vector<double> next_lp;  // log p(ids[j + 1] | ids[0..j]), float64 log-sum-exp
    for (size_t i = 0; i < ids.size(); i += chunk_) {
        uint32_t n = (uint32_t)std::min<size_t>(chunk_, ids.size() - i);
        forward(ids.data() + i, n, true);
        for (uint32_t r = 0; r < n; ++r) {
            const float* l = logits(r);
            s << (i + r ? "," : "") << topk_json(topk10(l, V_));
            if (i + r + 1 < ids.size()) {
                double mx = l[0], se = 0;
                for (uint32_t v = 1; v < V_; ++v) mx = std::max(mx, (double)l[v]);
                for (uint32_t v = 0; v < V_; ++v) se += std::exp((double)l[v] - mx);
                next_lp.push_back((double)l[ids[i + r + 1]] - mx - std::log(se));
            }
        }
    }
    s << "],\"logprob_next\":[";
    s.precision(17);
    for (size_t j = 0; j < next_lp.size(); ++j) s << (j ? "," : "") << next_lp[j];
    s << "],\"fast_prefill\":" << (fast_prefill ? "true" : "false") << "}";
    [[NSString stringWithUTF8String:s.str().c_str()] writeToFile:[NSString stringWithUTF8String:out_json.c_str()]
                                                       atomically:YES encoding:NSUTF8StringEncoding error:nil];
    return (long)ids.size();
}

std::map<long, std::unique_ptr<Engine>> g_engines;
long g_next = 1;

Engine* get(long h) {
    auto it = g_engines.find(h);
    if (it == g_engines.end()) { g_err = "invalid handle"; return nullptr; }
    return it->second.get();
}

std::string str_or(const char* s) { return s ? std::string(s) : std::string(); }

}  // namespace

extern "C" {

long ecq_open(const char* model_path, const char* metallib, const char* tokenizer_dir, long max_ctx) {
    @autoreleasepool {
        try {
            auto e = std::make_unique<Engine>();
            if (!e->open(str_or(model_path), str_or(metallib), str_or(tokenizer_dir), (uint32_t)(max_ctx > 0 ? max_ctx : 4096)))
                return -1;
            long h = g_next++;
            g_engines[h] = std::move(e);
            return h;
        } catch (const std::exception& ex) {
            return fail(ex.what());
        }
    }
}

long ecq_set_fast_prefill(long h, long on) {
    Engine* e = get(h);
    if (!e) return -1;
    e->fast_prefill = on != 0;
    return e->fast_prefill ? 1 : 0;
}

long ecq_load_cartridge(long h, const char* path) {
    @autoreleasepool {
        Engine* e = get(h);
        if (!e) return -1;
        try { return e->load_cartridge(str_or(path)); } catch (const std::exception& ex) { return fail(ex.what()); }
    }
}

long ecq_add_cartridge(long h, const char* path) {
    @autoreleasepool {
        Engine* e = get(h);
        if (!e) return -1;
        try { return e->add_cartridge(str_or(path)); } catch (const std::exception& ex) { return fail(ex.what()); }
    }
}

long ecq_clear_cartridges(long h) {
    @autoreleasepool {
        Engine* e = get(h);
        if (!e) return -1;
        try { return e->clear_cartridges(); } catch (const std::exception& ex) { return fail(ex.what()); }
    }
}

long ecq_cartridge_count(long h) {
    Engine* e = get(h);
    if (!e) return -1;
    return e->cartridge_count();
}

long ecq_load_mtp(long h, const char* path) {
    @autoreleasepool {
        Engine* e = get(h);
        if (!e) return -1;
        try { return e->load_mtp(str_or(path)); } catch (const std::exception& ex) { return fail(ex.what()); }
    }
}

long ecq_generate(long h, const char* prompt, long max_new, long chat, long echo, const char* out_json) {
    @autoreleasepool {
        Engine* e = get(h);
        if (!e) return -1;
        try {
            std::string p = str_or(prompt);
            std::vector<uint32_t> ids = e->tok.encode(chat ? Tokenizer::chat_prompt(p) : p);
            return e->generate(ids, max_new, echo != 0, str_or(out_json));
        } catch (const std::exception& ex) {
            return fail(ex.what());
        }
    }
}

long ecq_generate_ids(long h, const char* ids, long max_new, long echo, const char* out_json) {
    @autoreleasepool {
        Engine* e = get(h);
        if (!e) return -1;
        try { return e->generate(parse_ids(str_or(ids).c_str()), max_new, echo != 0, str_or(out_json)); }
        catch (const std::exception& ex) { return fail(ex.what()); }
    }
}

long ecq_score_ids(long h, const char* ids, const char* out_json) {
    @autoreleasepool {
        Engine* e = get(h);
        if (!e) return -1;
        try { return e->score(parse_ids(str_or(ids).c_str()), str_or(out_json)); }
        catch (const std::exception& ex) { return fail(ex.what()); }
    }
}

long ecq_tokenize(long h, const char* text, long chat, const char* out_path) {
    @autoreleasepool {
        Engine* e = get(h);
        if (!e) return -1;
        std::string t = str_or(text);
        std::vector<uint32_t> ids = e->tok.encode(chat ? Tokenizer::chat_prompt(t) : t);
        std::ostringstream s;
        for (size_t i = 0; i < ids.size(); ++i) s << (i ? " " : "") << ids[i];
        s << "\n";
        if (![[NSString stringWithUTF8String:s.str().c_str()] writeToFile:[NSString stringWithUTF8String:str_or(out_path).c_str()]
                                                                 atomically:YES encoding:NSUTF8StringEncoding error:nil])
            return fail("cannot write " + str_or(out_path));
        return (long)ids.size();
    }
}

double ecq_last_decode_tok_per_s(long h) {
    Engine* e = get(h);
    return e ? e->last_tps : -1.0;
}

double ecq_last_peak_rss_gib(long h) {
    Engine* e = get(h);
    return e ? e->last_rss : -1.0;
}

long ecq_reset(long h) {
    Engine* e = get(h);
    if (!e) return -1;
    e->reset();
    return 0;
}

long ecq_prefill(long h, const int* ids, long n) {
    @autoreleasepool {
        Engine* e = get(h);
        if (!e) return -1;
        static_assert(sizeof(int) == sizeof(int32_t), "int must be 32 bits");
        try { return e->prefill(reinterpret_cast<const int32_t*>(ids), n); } catch (const std::exception& ex) { return fail(ex.what()); }
    }
}

long ecq_set_sampling(long h, double temperature, double top_p, long top_k, long seed) {
    Engine* e = get(h);
    if (!e) return -1;
    if (!std::isfinite(temperature) || !std::isfinite(top_p)) return fail("temperature and top_p must be finite");
    e->temperature = temperature;
    e->top_p = top_p;
    e->top_k = top_k;
    if (seed >= 0) e->rng.seed((uint64_t)seed);
    return 0;
}

long ecq_sample(long h) {
    Engine* e = get(h);
    if (!e) return -1;
    try { return e->sample(); } catch (const std::exception& ex) { return fail(ex.what()); }
}

long ecq_step(long h, long id) {
    @autoreleasepool {
        Engine* e = get(h);
        if (!e) return -1;
        try { return e->step(id); } catch (const std::exception& ex) { return fail(ex.what()); }
    }
}

long ecq_position(long h) {
    Engine* e = get(h);
    return e ? (long)e->position() : -1;
}

long ecq_max_ctx(long h) {
    Engine* e = get(h);
    return e ? (long)e->max_ctx() : -1;
}

long ecq_is_stop(long h, long id) {
    Engine* e = get(h);
    if (!e) return -1;
    return e->stops.count((int32_t)id) ? 1 : 0;
}

long ecq_set_stop_ids(long h, const char* ids) {
    Engine* e = get(h);
    if (!e) return -1;
    std::vector<uint32_t> v = parse_ids(str_or(ids).c_str());
    if (v.empty()) return fail("ecq_set_stop_ids needs at least one id");
    e->stops = std::set<int32_t>(v.begin(), v.end());
    return (long)e->stops.size();
}

const char* ecq_last_error(void) { return g_err.c_str(); }

long ecq_print_last_error(void) {
    fprintf(stderr, "ectoquant: %s\n", g_err.c_str());
    return 0;
}

long ecq_close(long h) {
    @autoreleasepool {
        if (!g_engines.erase(h)) return fail("invalid handle");
        return 0;
    }
}

}  // extern "C"
