// The ectoquant.h C ABI on the CUDA engine (ectoquant.dll on Windows). Ids in, ids out: the library holds no
// tokenizer, so text prompts are rendered and tokenized by the host (the Python package does both). Sampling runs on
// the host from a pinned copy of the logits row; greedy reads the id the device argmax already wrote.
#ifdef _WIN32
#define NOMINMAX
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <psapi.h>
#endif

#include <cuda_runtime.h>
#if defined(__SSE2__) || defined(_M_X64) || defined(_M_IX86)
#define ECQ_HAS_SSE2 1
#include <emmintrin.h>
#else
#define ECQ_HAS_SSE2 0
#endif

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <functional>
#include <limits>
#include <fstream>
#include <map>
#include <memory>
#include <set>
#include <sstream>
#include <string>
#include <vector>

#include "ecqf.h"
#include "ectoquant.h"
#include "engine.h"
#include "json.h"
#include "sha256.h"

namespace {

using clock_type = std::chrono::steady_clock;

thread_local std::string g_err;

long fail(const std::string& msg) {
    g_err = msg;
    return -1;
}

std::string str_or(const char* s) { return s ? std::string(s) : std::string(); }

// Whitespace or comma separated non-negative ids.
bool parse_ids(const std::string& s, std::vector<int32_t>& out, std::string& err) {
    out.clear();
    size_t i = 0;
    while (i < s.size()) {
        const char c = s[i];
        if (c == ' ' || c == ',' || c == '\t' || c == '\n' || c == '\r') {
            ++i;
            continue;
        }
        if (c < '0' || c > '9') return (err = std::string("unexpected character '") + c + "' in the id list"), false;
        int64_t v = 0;
        while (i < s.size() && s[i] >= '0' && s[i] <= '9') {
            v = v * 10 + (s[i] - '0');
            if (v > INT32_MAX) return (err = "id out of range in the id list"), false;
            ++i;
        }
        out.push_back(static_cast<int32_t>(v));
    }
    return true;
}

// Paths cross this ABI as UTF-8; std::filesystem on Windows would read a narrow string in the ANSI code page.
std::filesystem::path u8path(const std::string& s) { return std::filesystem::path(std::u8string(s.begin(), s.end())); }

std::string u8str(const std::filesystem::path& p) {
    const std::u8string u = p.u8string();
    return std::string(u.begin(), u.end());
}

bool sha256_file_hex(const std::string& path, std::string& hex_out) {
    ecq::MappedFile f;
    std::string err;
    if (!f.open(path, err)) return false;
    const auto d = ecq::sha256(f.data(), static_cast<size_t>(f.size()));
    hex_out = ecq::hex(d.data(), d.size());
    return true;
}

// tokenizer.json and chat_template.jinja must be pinned by manifest.ecqf.provenance.sidecar_sha256 and match; every
// other pinned file present in the folder must match too. Fails closed, as the Metal library does.
bool verify_sidecars(const ecq::json::Value& manifest, const std::filesystem::path& dir, std::string& err) {
    const ecq::json::Value* e = manifest.find("ecqf");
    const ecq::json::Value* p = e ? e->find("provenance") : nullptr;
    const ecq::json::Value* pins = p ? p->find("sidecar_sha256") : nullptr;
    if (!pins || !pins->is_object() || pins->members.empty())
        return (err = "model carries no pinned sidecar hashes (provenance.sidecar_sha256); wrap it with python/wrap_ecqf.py"),
               false;
    for (const char* need : {"tokenizer.json", "chat_template.jinja"})
        if (!pins->find(need)) return (err = std::string("sidecar ") + need + " is not pinned by the model"), false;
    for (const auto& [name, want] : pins->members) {
        if (!want.is_string()) return (err = "pinned hash of " + name + " is not a string"), false;
        const bool required = name == "tokenizer.json" || name == "chat_template.jinja";
        const std::string path = u8str(dir / u8path(name));
        std::string got;
        if (!std::filesystem::exists(dir / u8path(name)) || !sha256_file_hex(path, got)) {
            if (required) return (err = "missing required sidecar " + path), false;
            continue;
        }
        if (got != want.str)
            return (err = "sidecar SHA-256 mismatch for " + path + " (pinned " + want.str + ", found " + got + ")"), false;
    }
    return true;
}

// Ids of named added tokens in a verified tokenizer.json.
bool added_token_ids(const std::string& path, std::map<std::string, int32_t>& ids, std::string& err) {
    ecq::MappedFile f;
    if (!f.open(path, err)) return false;
    ecq::json::Value j;
    if (!ecq::json::parse(reinterpret_cast<const char*>(f.data()), static_cast<size_t>(f.size()), j, err))
        return (err = path + ": " + err), false;
    const ecq::json::Value* added = j.find("added_tokens");
    if (!added || !added->is_array()) return (err = path + " has no added_tokens list"), false;
    for (const auto& a : added->items) {
        const ecq::json::Value* c = a.find("content");
        const ecq::json::Value* id = a.find("id");
        if (c && c->is_string() && id && id->is_number() && id->is_int && ids.count(c->str))
            ids[c->str] = static_cast<int32_t>(id->integer);
    }
    return true;
}

double peak_rss_gib() {
#ifdef _WIN32
    PROCESS_MEMORY_COUNTERS pmc{};
    if (GetProcessMemoryInfo(GetCurrentProcess(), &pmc, sizeof(pmc)))
        return static_cast<double>(pmc.PeakWorkingSetSize) / 1073741824.0;
#endif
    return 0.0;
}

uint64_t device_used_bytes() {
    size_t fr = 0, tot = 0;
    if (cudaMemGetInfo(&fr, &tot) != cudaSuccess) return 0;
    return static_cast<uint64_t>(tot - fr);
}

std::string json_escape(const std::string& s) {
    std::string o;
    for (unsigned char c : s) {
        if (c == '"' || c == '\\') {
            o += '\\';
            o += static_cast<char>(c);
        } else if (c < 0x20) {
            char b[8];
            std::snprintf(b, sizeof b, "\\u%04x", c);
            o += b;
        } else {
            o += static_cast<char>(c);
        }
    }
    return o;
}

// exp(x) for x <= 0, four at a time in SSE2 (baseline on every x64 CPU), to about 1 ulp: the Cephes expf polynomial.
// Below -87, where float runs out of normal numbers, the result is 0.
inline __m128 exp_neg4(__m128 x) {
    const __m128 lo = _mm_set1_ps(-87.0f);
    const __m128 under = _mm_cmplt_ps(x, lo);
    const __m128 xc = _mm_max_ps(x, lo);
    // round to nearest, as xc <= 0
    const __m128i n = _mm_cvttps_epi32(_mm_sub_ps(_mm_mul_ps(xc, _mm_set1_ps(1.44269504088896341f)), _mm_set1_ps(0.5f)));
    const __m128 fn = _mm_cvtepi32_ps(n);
    __m128 r = _mm_sub_ps(xc, _mm_mul_ps(fn, _mm_set1_ps(0.693359375f)));
    r = _mm_sub_ps(r, _mm_mul_ps(fn, _mm_set1_ps(-2.12194440e-4f)));
    __m128 p = _mm_set1_ps(1.9875691500e-4f);
    p = _mm_add_ps(_mm_mul_ps(p, r), _mm_set1_ps(1.3981999507e-3f));
    p = _mm_add_ps(_mm_mul_ps(p, r), _mm_set1_ps(8.3334519073e-3f));
    p = _mm_add_ps(_mm_mul_ps(p, r), _mm_set1_ps(4.1665795894e-2f));
    p = _mm_add_ps(_mm_mul_ps(p, r), _mm_set1_ps(1.6666665459e-1f));
    p = _mm_add_ps(_mm_mul_ps(p, r), _mm_set1_ps(5.0000001201e-1f));
    const __m128 y = _mm_add_ps(_mm_add_ps(_mm_mul_ps(_mm_mul_ps(p, r), r), r), _mm_set1_ps(1.0f));
    const __m128 scale = _mm_castsi128_ps(_mm_slli_epi32(_mm_add_epi32(n, _mm_set1_epi32(127)), 23));
    return _mm_andnot_ps(under, _mm_mul_ps(y, scale));
}

// One lane of exp_neg4, so a weight is the same bits on either path.
inline float exp_neg(float x) { return _mm_cvtss_f32(exp_neg4(_mm_set_ss(x))); }

float max_of(const float* L, uint32_t n) {
    __m128 a = _mm_set1_ps(-std::numeric_limits<float>::infinity()), b = a;
    uint32_t i = 0;
    for (; i + 8 <= n; i += 8) {
        a = _mm_max_ps(a, _mm_loadu_ps(L + i));
        b = _mm_max_ps(b, _mm_loadu_ps(L + i + 4));
    }
    float t[4];
    _mm_storeu_ps(t, _mm_max_ps(a, b));
    float m = std::max(std::max(t[0], t[1]), std::max(t[2], t[3]));
    for (; i < n; ++i) m = std::max(m, L[i]);
    return m;
}

// wp[i] = exp((L[i] - m) * it) over n ids.
void weights(const float* L, float m, float it, float* wp, uint32_t n) {
    const __m128 vm = _mm_set1_ps(m), vt = _mm_set1_ps(it);
    uint32_t i = 0;
    for (; i + 4 <= n; i += 4) _mm_storeu_ps(wp + i, exp_neg4(_mm_mul_ps(_mm_sub_ps(_mm_loadu_ps(L + i), vm), vt)));
    for (; i < n; ++i) wp[i] = exp_neg((L[i] - m) * it);
}

// Appends to out every i < n with v[i] >= t (t may be -inf), skipping four at a time.
void collect_ge(const float* v, float t, uint32_t n, std::vector<uint32_t>& out) {
    uint32_t i = 0;
#if ECQ_HAS_SSE2
    const __m128 vt = _mm_set1_ps(t);
    for (; i + 4 <= n; i += 4) {
        const int mask = _mm_movemask_ps(_mm_cmpge_ps(_mm_loadu_ps(v + i), vt));
        if (!mask) continue;
        for (int j = 0; j < 4; ++j)
            if (mask & (1 << j)) out.push_back(i + j);
    }
#endif
    for (; i < n; ++i)
        if (v[i] >= t) out.push_back(i);
}

// xoshiro256** seeded through splitmix64.
struct Rng {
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
    double uniform() { return static_cast<double>(next() >> 11) * (1.0 / 9007199254740992.0); }  // [0, 1)
};

struct Session {
    ecq::Model model;
    ecq::cuda::TextConfig cfg;
    ecq::cuda::Engine eng;
    std::string model_path;
    std::set<int32_t> stops;
    float* h_logits = nullptr;  // pinned, cfg.vocab floats
    double temperature = 0.0, top_p = 1.0;
    long top_k = 0;
    Rng rng;
    bool fast_prefill = true;
    double open_seconds = 0.0, last_tps = 0.0, last_rss = 0.0;
    uint64_t used_peak = 0;
    // sampling scratch
    std::vector<float> w;         // unnormalized probabilities, one per vocabulary id
    std::vector<double> blk;      // their sums per kBlock ids
    std::vector<double> hist;     // nucleus histogram, keyed by the high bits of a weight
    std::vector<float> heap;      // top_k threshold scan
    std::vector<uint32_t> keep, boundary;
    static constexpr uint32_t kBlock = 256;

    ~Session() {
        if (h_logits) cudaFreeHost(h_logits);
    }

    void note_device() { used_peak = std::max(used_peak, device_used_bytes()); }

    bool prefill(const int32_t* ids, size_t n, std::string& err) {
        if (fast_prefill) return eng.prefill(std::vector<int32_t>(ids, ids + n), nullptr, err);
        for (size_t i = 0; i < n; ++i)
            if (!eng.prefill(std::vector<int32_t>{ids[i]}, nullptr, err)) return false;
        return true;
    }

    bool step(int32_t id, std::string& err) {
        if (!eng.set_token(id, err)) return false;
        return eng.decode_step(true, nullptr, err);
    }

    int32_t draw_from(const std::vector<uint32_t>& ids, double mass) {
        double u = rng.uniform() * mass;
        for (uint32_t i : ids) {
            u -= w[i];
            if (u < 0.0) return static_cast<int32_t>(i);
        }
        return static_cast<int32_t>(ids.back());
    }

    // Sorts ids by weight, largest first and ties to the lower id, and keeps the shortest prefix whose mass reaches
    // top_p of Z. Returns the kept mass.
    double nucleus_sorted(std::vector<uint32_t>& ids, double Z) {
        std::sort(ids.begin(), ids.end(), [&](uint32_t a, uint32_t b) { return w[a] != w[b] ? w[a] > w[b] : a < b; });
        const double target = top_p * Z;
        double cum = 0.0;
        size_t n = 0;
        while (n < ids.size()) {
            cum += w[ids[n++]];
            if (cum >= target) break;
        }
        ids.resize(n);
        return cum;
    }

    // Temperature, then top_k (the ids whose logit is at least the k-th largest), then top_p (nucleus: the fewest most
    // likely ids whose mass reaches top_p, the id that crosses included, ties to the lower id), then one draw. Without
    // top_k the nucleus is found exactly from a histogram keyed on the float bits of each weight, which order the same
    // way as the weights, so only the bucket holding the boundary is sorted.
    bool sample(int32_t& out, std::string& err) {
        if (temperature <= 0.0) return eng.last_token(out, err);
        const uint32_t V = cfg.vocab;
        if (!eng.copy_last_logits(h_logits, err)) return false;
        const float* L = h_logits;
        const float it = static_cast<float>(1.0 / temperature);
        const float m = max_of(L, V);
        if (!std::isfinite(m)) return (err = "logits are not finite"), false;
        const bool use_p = top_p > 0.0 && top_p < 1.0;
        w.resize(V);
        float* wp = w.data();

        if (top_k > 0 && static_cast<uint32_t>(top_k) < V) {
            const size_t k = static_cast<size_t>(top_k);
            // A min heap of the k largest logits seen; blocks of four below its least member are skipped.
            heap.assign(L, L + k);
            std::make_heap(heap.begin(), heap.end(), std::greater<float>());
            auto offer = [&](float l) {
                if (l > heap.front()) {
                    std::pop_heap(heap.begin(), heap.end(), std::greater<float>());
                    heap.back() = l;
                    std::push_heap(heap.begin(), heap.end(), std::greater<float>());
                }
            };
            uint32_t i = static_cast<uint32_t>(k);
            for (; i + 4 <= V; i += 4)
                if (_mm_movemask_ps(_mm_cmpgt_ps(_mm_loadu_ps(L + i), _mm_set1_ps(heap.front()))))
                    for (uint32_t j = 0; j < 4; ++j) offer(L[i + j]);
            for (; i < V; ++i) offer(L[i]);
            keep.clear();
            collect_ge(L, heap.front(), V, keep);
            double Z = 0.0;
            for (uint32_t id : keep) {
                wp[id] = exp_neg((L[id] - m) * it);
                Z += wp[id];
            }
            if (!(Z > 0.0)) return (err = "no token has a positive probability"), false;
            out = draw_from(keep, use_p ? nucleus_sorted(keep, Z) : Z);
            return true;
        }

        weights(L, m, it, wp, V);
        const uint32_t nb = (V + kBlock - 1) / kBlock;
        blk.resize(nb);
        double Z = 0.0;
        for (uint32_t b = 0; b < nb; ++b) {
            const uint32_t lo = b * kBlock, hi = std::min(V, lo + kBlock);
            float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
            uint32_t i = lo;
            for (; i + 8 <= hi; i += 8)
                for (int j = 0; j < 8; ++j) acc[j] += wp[i + j];
            double s = 0.0;
            for (; i < hi; ++i) s += wp[i];
            for (float a : acc) s += a;
            blk[b] = s;
            Z += s;
        }
        if (!(Z > 0.0)) return (err = "no token has a positive probability"), false;

        if (!use_p) {
            double u = rng.uniform() * Z;
            uint32_t b = 0;
            for (; b + 1 < nb; ++b) {
                if (u < blk[b]) break;
                u -= blk[b];
            }
            const uint32_t lo = b * kBlock, hi = std::min(V, lo + kBlock);
            uint32_t last = lo;
            for (uint32_t i = lo; i < hi; ++i) {
                if (wp[i] > 0.f) last = i;
                u -= wp[i];
                if (u < 0.0) {
                    out = static_cast<int32_t>(i);
                    return true;
                }
            }
            out = static_cast<int32_t>(last);  // rounding left u at the block's end
            return true;
        }

        // Weights lie in [0, 1], so bits >> 19 (exponent and 4 mantissa bits) is a key in [0, 2032] that never orders
        // two weights the wrong way.
        constexpr uint32_t kKeys = (0x3F800000u >> 19) + 1;
        auto key = [&](uint32_t i) {
            uint32_t bits;
            std::memcpy(&bits, wp + i, 4);
            return bits >> 19;
        };
        hist.assign(kKeys, 0.0);
        for (uint32_t i = 0; i < V; ++i) hist[key(i)] += wp[i];
        double Zh = 0.0;
        for (double hv : hist) Zh += hv;
        const double target = top_p * Zh;
        double cum = 0.0;
        uint32_t B = kKeys - 1;
        while (B > 0 && cum + hist[B] < target) cum += hist[B--];
        const uint32_t floor_bits = B << 19;
        float floor_w;
        std::memcpy(&floor_w, &floor_bits, 4);
        keep.clear();
        boundary.clear();
        collect_ge(wp, floor_w, V, boundary);  // key >= B
        size_t nk = 0;
        for (uint32_t id : boundary)
            if (key(id) > B) keep.push_back(id);
            else boundary[nk++] = id;
        boundary.resize(nk);
        std::sort(boundary.begin(), boundary.end(),
                  [&](uint32_t a, uint32_t b) { return w[a] != w[b] ? w[a] > w[b] : a < b; });
        double mass = cum;
        for (uint32_t i : boundary) {
            keep.push_back(i);
            mass += w[i];
            if (mass >= target) break;
        }
        out = draw_from(keep, mass);
        return true;
    }
};

std::map<long, std::unique_ptr<Session>> g_sessions;
long g_next = 1;

Session* get(long h) {
    auto it = g_sessions.find(h);
    if (it == g_sessions.end()) {
        g_err = "invalid handle";
        return nullptr;
    }
    return it->second.get();
}

std::string top10_json(const float* l, uint32_t V) {
    std::vector<std::pair<float, uint32_t>> best;
    best.reserve(11);
    for (uint32_t i = 0; i < V; ++i) {
        if (best.size() == 10 && l[i] <= best.back().first) continue;
        auto pos = std::find_if(best.begin(), best.end(), [&](const auto& b) { return l[i] > b.first; });
        best.insert(pos, {l[i], i});
        if (best.size() > 10) best.pop_back();
    }
    std::ostringstream s;
    s << "[";
    char b[64];
    for (size_t k = 0; k < best.size(); ++k) {
        std::snprintf(b, sizeof b, "%s[%u,%.6f]", k ? "," : "", best[k].second, best[k].first);
        s << b;
    }
    s << "]";
    return s.str();
}

long refuse(const char* what) {
    return fail(std::string(what) +
                " is not supported by the CUDA library, which holds no tokenizer: tokenize on the host and use "
                "ecq_prefill, ecq_sample and ecq_step (or ecq_generate_ids)");
}

}  // namespace

extern "C" {

long ecq_open(const char* model_path, const char* /*metallib*/, const char* tokenizer_dir, long max_ctx) {
    try {
        const auto t0 = clock_type::now();
        auto s = std::make_unique<Session>();
        s->model_path = str_or(model_path);
        std::string err;
        if (cudaFree(nullptr) != cudaSuccess) return fail("no CUDA device could be opened");
        if (!s->model.open(s->model_path, err)) return fail("open " + s->model_path + ": " + err);
        const std::filesystem::path dir = str_or(tokenizer_dir).empty()
                                              ? u8path(s->model_path).parent_path()
                                              : u8path(str_or(tokenizer_dir));
        if (!verify_sidecars(s->model.manifest(), dir, err)) return fail(err);
        const std::filesystem::path cfg_path = dir / "config.json";
        if (!ecq::cuda::read_text_config(s->model, std::filesystem::exists(cfg_path) ? u8str(cfg_path) : "", s->cfg, err))
            return fail("config: " + err);
        std::map<std::string, int32_t> named = {{"<|im_end|>", -1}, {"<|endoftext|>", -1}};
        if (!added_token_ids(u8str(dir / "tokenizer.json"), named, err)) return fail(err);
        for (int32_t id : s->cfg.eos) s->stops.insert(id);
        for (const auto& [name, id] : named)
            if (id >= 0) s->stops.insert(id);
        if (s->stops.empty()) return fail("no stop ids: the model has no eos id and the tokenizer has no <|im_end|>");
        ecq::cuda::EngineOptions opt;
        opt.max_ctx = static_cast<uint32_t>(max_ctx > 0 ? max_ctx : 4096);
        opt.max_chunk = 512;
        const char* kv_f32_env = std::getenv("ECTOQUANT_KV_F32");
        opt.kv_f16 = !(kv_f32_env && kv_f32_env[0] && std::strcmp(kv_f32_env, "0") != 0);
        if (!s->eng.load(s->model, s->cfg, opt, err)) return fail("load: " + err);
        if (cudaMallocHost(reinterpret_cast<void**>(&s->h_logits), sizeof(float) * s->cfg.vocab) != cudaSuccess)
            return fail("cannot allocate the pinned logits buffer");
        s->rng.seed(static_cast<uint64_t>(clock_type::now().time_since_epoch().count()));
        s->open_seconds = std::chrono::duration<double>(clock_type::now() - t0).count();
        s->note_device();
        const long h = g_next++;
        g_sessions[h] = std::move(s);
        return h;
    } catch (const std::exception& ex) {
        return fail(ex.what());
    }
}

long ecq_load_cartridge(long h, const char* path) {
    Session* s = get(h);
    if (!s) return -1;
    std::string err;
    const long n = s->eng.load_cartridge(str_or(path), err);
    return n < 0 ? fail(err) : n;
}

long ecq_add_cartridge(long h, const char* path) {
    Session* s = get(h);
    if (!s) return -1;
    std::string err;
    const long n = s->eng.add_cartridge(str_or(path), err);
    return n < 0 ? fail(err) : n;
}

long ecq_clear_cartridges(long h) {
    Session* s = get(h);
    if (!s) return -1;
    std::string err;
    return s->eng.clear_cartridges(err) < 0 ? fail(err) : 0;
}

long ecq_cartridge_count(long h) {
    Session* s = get(h);
    return s ? s->eng.cartridge_count() : -1;
}

// Batched prefill (the tiled GEMM for passes of 8 tokens or more, f32 accumulation) is this library's default and was
// checked against the reference; off feeds the prompt one token per pass through the decode kernels.
long ecq_set_fast_prefill(long h, long on) {
    Session* s = get(h);
    if (!s) return -1;
    s->fast_prefill = on != 0;
    return s->fast_prefill ? 1 : 0;
}

long ecq_load_mtp(long h, const char* /*mtp_path*/) {
    if (!get(h)) return -1;
    return fail("multi-token prediction heads are not supported by the CUDA library");
}

long ecq_generate(long h, const char* /*prompt*/, long /*max_new*/, long /*chat*/, long /*echo*/,
                  const char* /*out_json*/) {
    if (!get(h)) return -1;
    return refuse("ecq_generate (a text prompt)");
}

long ecq_generate_ids(long h, const char* ids_text, long max_new, long echo, const char* out_json) {
    Session* s = get(h);
    if (!s) return -1;
    try {
        std::string err;
        std::vector<int32_t> prompt;
        if (!parse_ids(str_or(ids_text), prompt, err)) return fail(err);
        if (prompt.empty()) return fail("empty prompt");
        if (max_new < 1) return fail("max_new_tokens must be at least 1");
        const std::string jpath = str_or(out_json);
        const bool log = !jpath.empty();
        if (!s->eng.reset(err)) return fail(err);
        const auto t0 = clock_type::now();
        if (!s->prefill(prompt.data(), prompt.size(), err)) return fail(err);
        s->note_device();
        std::vector<int32_t> out;
        std::vector<std::string> steps;
        std::string finish = "length";
        double ttft = 0.0;
        auto t1 = t0;
        while (true) {
            if (log) {
                if (!s->eng.copy_last_logits(s->h_logits, err)) return fail(err);
                steps.push_back(top10_json(s->h_logits, s->cfg.vocab));
            }
            int32_t id = 0;
            if (!s->sample(id, err)) return fail(err);
            out.push_back(id);
            if (out.size() == 1) {
                t1 = clock_type::now();
                ttft = std::chrono::duration<double>(t1 - t0).count();
            }
            if (echo) {
                std::printf("%s%d", out.size() > 1 ? " " : "", id);
                std::fflush(stdout);
            }
            if (s->stops.count(id)) {
                finish = "stop";
                break;
            }
            if (static_cast<long>(out.size()) >= max_new) break;
            if (s->eng.position() + 1 > s->eng.options().max_ctx) {
                finish = "context";
                break;
            }
            if (!s->step(id, err)) return fail(err);
        }
        if (echo) std::printf("\n");
        const double dec = std::chrono::duration<double>(clock_type::now() - t1).count();
        s->note_device();
        s->last_tps = out.size() > 1 && dec > 0 ? (out.size() - 1) / dec : 0.0;
        s->last_rss = peak_rss_gib();
        if (log) {
            std::ostringstream j;
            char b[1024];
            std::snprintf(b, sizeof b,
                          "{\"runner\":\"ectoquant-cuda\",\"model\":\"%s\",\"ecpl\":\"%s\",\"prompt_tokens\":%zu,"
                          "\"new_tokens\":%zu,\"finish\":\"%s\",\"open_seconds\":%.4f,\"first_token_seconds\":%.4f,"
                          "\"decode_seconds\":%.4f,\"decode_tok_per_s\":%.4f,\"peak_rss_gib\":%.4f,"
                          "\"device_used_peak_gib\":%.4f,\"engine_device_gib\":%.4f,\"kv_cache\":\"f16\","
                          "\"max_ctx\":%u,\"fast_prefill\":%s,\"temperature\":%.6g,\"top_p\":%.6g,\"top_k\":%ld,",
                          json_escape(s->model_path).c_str(), json_escape(s->eng.cartridge_label()).c_str(),
                          prompt.size(), out.size(), finish.c_str(), s->open_seconds, ttft, dec, s->last_tps,
                          s->last_rss, s->used_peak / 1073741824.0, s->eng.device_bytes() / 1073741824.0,
                          s->eng.options().max_ctx, s->fast_prefill ? "true" : "false", s->temperature, s->top_p,
                          s->top_k);
            j << b << "\"prompt_ids\":[";
            for (size_t i = 0; i < prompt.size(); ++i) j << (i ? "," : "") << prompt[i];
            j << "],\"output_ids\":[";
            for (size_t i = 0; i < out.size(); ++i) j << (i ? "," : "") << out[i];
            j << "],\"steps\":[";
            for (size_t i = 0; i < steps.size(); ++i)
                j << (i ? "," : "") << "{\"pos\":" << (prompt.size() - 1 + i) << ",\"top10\":" << steps[i] << "}";
            j << "]}\n";
            std::ofstream f(u8path(jpath), std::ios::binary);
            if (!(f << j.str())) return fail("cannot write " + jpath);
        }
        return static_cast<long>(out.size());
    } catch (const std::exception& ex) {
        return fail(ex.what());
    }
}

long ecq_score_ids(long h, const char* /*ids*/, const char* /*out_json*/) {
    if (!get(h)) return -1;
    return fail("ecq_score_ids is not supported by the CUDA library yet; ecq_cuda generate --logits-out writes logits rows");
}

long ecq_tokenize(long h, const char* /*text*/, long /*chat*/, const char* /*out_path*/) {
    if (!get(h)) return -1;
    return refuse("ecq_tokenize");
}

double ecq_last_decode_tok_per_s(long h) {
    Session* s = get(h);
    return s ? s->last_tps : -1.0;
}

double ecq_last_peak_rss_gib(long h) {
    Session* s = get(h);
    return s ? s->last_rss : -1.0;
}

const char* ecq_last_error(void) { return g_err.c_str(); }

long ecq_print_last_error(void) {
    std::fprintf(stderr, "ectoquant: %s\n", g_err.c_str());
    return 0;
}

long ecq_close(long h) {
    if (!g_sessions.erase(h)) return fail("invalid handle");
    return 0;
}

long ecq_reset(long h) {
    Session* s = get(h);
    if (!s) return -1;
    std::string err;
    return s->eng.reset(err) ? 0 : fail(err);
}

long ecq_prefill(long h, const int* ids, long n) {
    Session* s = get(h);
    if (!s) return -1;
    if (!ids || n < 1) return fail("ecq_prefill needs at least one id");
    std::string err;
    static_assert(sizeof(int) == sizeof(int32_t), "int must be 32 bits");
    if (!s->prefill(reinterpret_cast<const int32_t*>(ids), static_cast<size_t>(n), err)) return fail(err);
    s->note_device();
    return static_cast<long>(s->eng.position());
}

long ecq_set_sampling(long h, double temperature, double top_p, long top_k, long seed) {
    Session* s = get(h);
    if (!s) return -1;
    if (!std::isfinite(temperature) || !std::isfinite(top_p)) return fail("temperature and top_p must be finite");
    s->temperature = temperature;
    s->top_p = top_p;
    s->top_k = top_k;
    if (seed >= 0) s->rng.seed(static_cast<uint64_t>(seed));
    return 0;
}

long ecq_sample(long h) {
    Session* s = get(h);
    if (!s) return -1;
    if (s->eng.position() == 0) return fail("nothing to sample from: prefill first");
    std::string err;
    int32_t id = 0;
    return s->sample(id, err) ? id : fail(err);
}

long ecq_step(long h, long id) {
    Session* s = get(h);
    if (!s) return -1;
    if (s->eng.position() == 0) return fail("prefill before stepping");
    std::string err;
    if (!s->step(static_cast<int32_t>(id), err)) return fail(err);
    return static_cast<long>(s->eng.position());
}

long ecq_position(long h) {
    Session* s = get(h);
    return s ? static_cast<long>(s->eng.position()) : -1;
}

long ecq_max_ctx(long h) {
    Session* s = get(h);
    return s ? static_cast<long>(s->eng.options().max_ctx) : -1;
}

long ecq_is_stop(long h, long id) {
    Session* s = get(h);
    if (!s) return -1;
    return s->stops.count(static_cast<int32_t>(id)) ? 1 : 0;
}

long ecq_set_stop_ids(long h, const char* ids) {
    Session* s = get(h);
    if (!s) return -1;
    std::vector<int32_t> v;
    std::string err;
    if (!parse_ids(str_or(ids), v, err)) return fail(err);
    s->stops = std::set<int32_t>(v.begin(), v.end());
    return static_cast<long>(s->stops.size());
}

}  // extern "C"
