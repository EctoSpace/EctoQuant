// ecq_cuda: CUDA harness (phase 1 qlinear checks, phase 2 generation).
//
//   ecq_cuda info MODEL.ecqf
//       Opens the model (header, both digests, tensor table, modules) and prints its geometry as JSON, all read
//       from the file, plus whether the CUDA kernels support every qlinear module.
//   ecq_cuda qlinear JOB.json
//       Runs qlinear cases on the GPU. JOB: {"model": path, "time_iters": n, "cases": [{"module": name,
//       "x": f32 file [n_tokens, in], "n_tokens": n, "theta": f32 file [S, in/2] or null (file plate),
//       "y": output f32 file [n_tokens, out], "cartridges": optional [.ecpl paths] stacked over the plate}]}.
//       Prints one timing line per case.
//   ecq_cuda generate MODEL.ecqf --ids A,B,C [options]
//       Greedy generation through the full model (engine.h); prints timings and memory as JSON. --stop IDS adds
//       stop ids to the eos ids from config.json (a chat turn ends at <|im_end|>). --ecpl FILE (repeatable) stacks
//       cartridges in order; --logits-out FILE writes each step's logits row (f32); --swap-test then clears the
//       stack and loads it again, comparing ids and logit bits; --ecpl-refuse FILE must be refused by add_cartridge
//       with the stack left as it was. --kv-f32 keeps the KV cache in f32 (default fp16). See cmd_generate.

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <filesystem>
#include <cstring>
#include <fstream>
#include <map>
#include <set>
#include <sstream>
#include <type_traits>
#include <string>
#include <vector>

#include "ecpl.h"
#include "ecqf.h"
#include "json.h"
#include "engine.h"
#include "qlinear.cuh"
#include "sha256.h"

namespace {

std::string jstr(const std::string& s) {
    std::string o = "\"";
    for (char c : s) {
        if (c == '"' || c == '\\') {
            o.push_back('\\');
            o.push_back(c);
        } else if (static_cast<unsigned char>(c) < 0x20) {
            char buf[8];
            std::snprintf(buf, sizeof buf, "\\u%04x", c);
            o += buf;
        } else {
            o.push_back(c);
        }
    }
    return o + "\"";
}

std::string jids(const std::vector<int32_t>& v) {
    std::string o = "[";
    for (size_t i = 0; i < v.size(); ++i) o += (i ? ", " : "") + std::to_string(v[i]);
    return o + "]";
}

template <typename K>
std::string jmap(const std::map<K, uint64_t>& m) {
    std::ostringstream o;
    o << "{";
    bool first = true;
    for (const auto& [k, v] : m) {
        if (!first) o << ", ";
        first = false;
        if constexpr (std::is_same_v<K, std::string>) o << jstr(k);
        else o << jstr(std::to_string(k));
        o << ": " << v;
    }
    o << "}";
    return o.str();
}

bool read_file(const std::string& path, std::vector<char>& out, std::string& err) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) return (err = "cannot open " + path), false;
    std::streamsize n = f.tellg();
    f.seekg(0);
    out.resize(static_cast<size_t>(n));
    if (n > 0 && !f.read(out.data(), n)) return (err = "cannot read " + path), false;
    return true;
}

bool read_f32(const std::string& path, size_t count, std::vector<float>& out, std::string& err) {
    std::vector<char> raw;
    if (!read_file(path, raw, err)) return false;
    if (raw.size() != count * sizeof(float))
        return (err = path + " holds " + std::to_string(raw.size()) + " bytes, expected " +
                      std::to_string(count * sizeof(float))), false;
    out.resize(count);
    std::memcpy(out.data(), raw.data(), raw.size());
    return true;
}

// Reads cartridges on the CPU only and prints one JSON line each: header facts, plate count, and a SHA-256 over
// every plate's f32 deltas in name order, so a reader in another language can check the decode bit for bit.
int cmd_ecpl(int argc, char** argv) {
    ecq::Model model;
    std::string err;
    if (!model.open(argv[2], err)) {
        std::fprintf(stderr, "open: %s\n", err.c_str());
        return 1;
    }
    int bad = 0;
    for (int i = 3; i < argc; ++i) {
        ecq::Cartridge c;
        if (!ecq::read_cartridge(argv[i], model, c, err)) {
            std::printf("{\"file\": %s, \"ok\": false, \"error\": %s}\n",
                        jstr(std::filesystem::path(argv[i]).filename().string()).c_str(), jstr(err).c_str());
            ++bad;
            continue;
        }
        std::vector<uint8_t> all;
        size_t values = 0;
        for (const auto& [name, p] : c.plates) {
            const auto* b = reinterpret_cast<const uint8_t*>(p.delta.data());
            all.insert(all.end(), b, b + p.delta.size() * sizeof(float));
            values += p.delta.size();
        }
        const auto h = ecq::sha256(all.data(), all.size());
        std::printf("{\"file\": %s, \"ok\": true, \"name\": %s, \"flags\": %u, \"plates\": %zu, \"stored\": %llu, "
                    "\"raw\": %llu, \"values\": %zu, \"delta_sha256\": \"%s\"}\n",
                    jstr(std::filesystem::path(argv[i]).filename().string()).c_str(), jstr(c.name).c_str(), c.flags,
                    c.plates.size(), static_cast<unsigned long long>(c.stored_bytes),
                    static_cast<unsigned long long>(c.raw_bytes), values, ecq::hex(h.data(), h.size()).c_str());
    }
    return bad ? 3 : 0;
}

int cmd_info(const std::string& path) {
    ecq::Model m;
    std::string err;
    if (!m.open(path, err)) {
        std::fprintf(stderr, "ecq_cuda info: %s\n", err.c_str());
        return 1;
    }
    const auto& g = m.geometry();
    std::map<uint64_t, uint64_t> bits, ins, outs, blocks, groups;
    std::map<std::string, uint64_t> stride_sets;
    uint64_t plates = 0, plates_nonzero = 0, unsupported = 0;
    std::string first_unsupported;
    for (const auto& q : m.qlinears()) {
        bits[q.bits]++;
        ins[q.in]++;
        outs[q.out]++;
        blocks[q.block_size]++;
        groups[q.group_size]++;
        std::string ss = "[";
        for (size_t i = 0; i < q.strides.size(); ++i) ss += (i ? "," : "") + std::to_string(q.strides[i]);
        stride_sets[ss + "]"]++;
        if (q.theta) {
            plates++;
            const float* th = reinterpret_cast<const float*>(m.bytes(*q.theta));
            for (uint64_t i = 0; i < q.theta->nbytes / 4; ++i)
                if (th[i] != 0.f) {
                    plates_nonzero++;
                    break;
                }
        }
        if (std::string why = ecq::cuda::unsupported_reason(q); !why.empty()) {
            if (!unsupported) first_unsupported = q.name + ": " + why;
            unsupported++;
        }
    }
    const auto& h = m.header();
    std::printf("{\n");
    std::printf("  \"version\": \"%u.%u\",\n", h.version_major, h.version_minor);
    std::printf("  \"file_size\": %llu,\n", static_cast<unsigned long long>(h.file_size));
    std::printf("  \"tensor_count\": %llu,\n", static_cast<unsigned long long>(h.tensor_count));
    std::printf("  \"manifest_nbytes\": %llu,\n", static_cast<unsigned long long>(h.manifest_nbytes));
    std::printf("  \"fingerprint\": %s,\n", jstr(m.fingerprint_hex()).c_str());
    std::printf("  \"digests_verified\": [\"manifest_sha256\", \"tensor_table_sha256\"],\n");
    std::printf("  \"num_layers\": %llu,\n", static_cast<unsigned long long>(g.num_layers));
    std::printf("  \"hidden\": %llu,\n", static_cast<unsigned long long>(g.hidden));
    std::printf("  \"intermediate\": %llu,\n", static_cast<unsigned long long>(g.intermediate));
    std::printf("  \"heads\": %llu,\n", static_cast<unsigned long long>(g.heads));
    std::printf("  \"kv_heads\": %llu,\n", static_cast<unsigned long long>(g.kv_heads));
    std::printf("  \"head_dim\": %llu,\n", static_cast<unsigned long long>(g.head_dim));
    std::printf("  \"vocab\": %llu,\n", static_cast<unsigned long long>(g.vocab));
    std::printf("  \"layer_types\": %s,\n", jmap(g.layer_types).c_str());
    std::printf("  \"module_types\": %s,\n", jmap(m.module_type_counts()).c_str());
    std::printf("  \"qlinear\": %zu,\n", m.qlinears().size());
    std::printf("  \"qlinear_bits\": %s,\n", jmap(bits).c_str());
    std::printf("  \"qlinear_in\": %s,\n", jmap(ins).c_str());
    std::printf("  \"qlinear_out\": %s,\n", jmap(outs).c_str());
    std::printf("  \"block_size\": %s,\n", jmap(blocks).c_str());
    std::printf("  \"group_size\": %s,\n", jmap(groups).c_str());
    std::printf("  \"phase_strides\": %s,\n", jmap(stride_sets).c_str());
    std::printf("  \"plates\": %llu,\n", static_cast<unsigned long long>(plates));
    std::printf("  \"plates_nonzero\": %llu,\n", static_cast<unsigned long long>(plates_nonzero));
    std::printf("  \"cuda_unsupported\": %llu,\n", static_cast<unsigned long long>(unsupported));
    std::printf("  \"cuda_first_unsupported\": %s\n", unsupported ? jstr(first_unsupported).c_str() : "null");
    std::printf("}\n");
    return 0;
}

#define CK(call)                                                                        \
    do {                                                                                \
        cudaError_t e_ = (call);                                                        \
        if (e_ != cudaSuccess) {                                                        \
            std::fprintf(stderr, "%s\n", ecq::cuda::cuda_error(#call, e_).c_str());     \
            return 1;                                                                   \
        }                                                                               \
    } while (0)

int cmd_qlinear(const std::string& job_path) {
    std::string err;
    std::vector<char> raw;
    ecq::json::Value job;
    if (!read_file(job_path, raw, err) || !ecq::json::parse(raw.data(), raw.size(), job, err)) {
        std::fprintf(stderr, "ecq_cuda qlinear: %s\n", err.c_str());
        return 1;
    }
    std::string model_path;
    uint64_t iters = 20;
    if (!ecq::json::get_string(job, "model", model_path, err)) {
        std::fprintf(stderr, "job: %s\n", err.c_str());
        return 1;
    }
    if (job.find("time_iters")) ecq::json::get_u64(job, "time_iters", iters, err);
    const ecq::json::Value* cases = job.find("cases");
    if (!cases || !cases->is_array()) {
        std::fprintf(stderr, "job: no cases array\n");
        return 1;
    }

    int dev = 0;
    cudaDeviceProp prop{};
    CK(cudaGetDevice(&dev));
    CK(cudaGetDeviceProperties(&prop, dev));
    std::printf("device %s cc %d.%d, %d SMs\n", prop.name, prop.major, prop.minor, prop.multiProcessorCount);

    ecq::Model m;
    if (!m.open(model_path, err)) {
        std::fprintf(stderr, "model: %s\n", err.c_str());
        return 1;
    }
    std::printf("model %llu tensors, %zu qlinear, %llu layers, hidden %llu, fingerprint %.16s\n",
                static_cast<unsigned long long>(m.header().tensor_count), m.qlinears().size(),
                static_cast<unsigned long long>(m.geometry().num_layers),
                static_cast<unsigned long long>(m.geometry().hidden), m.fingerprint_hex().c_str());

    cudaStream_t stream;
    CK(cudaStreamCreate(&stream));
    cudaEvent_t ev0, ev1;
    CK(cudaEventCreate(&ev0));
    CK(cudaEventCreate(&ev1));

    for (size_t ci = 0; ci < cases->items.size(); ++ci) {
        const auto& c = cases->items[ci];
        std::string mod, xpath, ypath;
        uint64_t nt = 0;
        if (!ecq::json::get_string(c, "module", mod, err) || !ecq::json::get_string(c, "x", xpath, err) ||
            !ecq::json::get_string(c, "y", ypath, err) || !ecq::json::get_u64(c, "n_tokens", nt, err)) {
            std::fprintf(stderr, "case %zu: %s\n", ci, err.c_str());
            return 1;
        }
        const ecq::QLinearDesc* d = m.qlinear(mod);
        if (!d) {
            std::fprintf(stderr, "case %zu: no qlinear module %s\n", ci, mod.c_str());
            return 1;
        }
        std::vector<float> x;
        if (!read_f32(xpath, nt * d->in, x, err)) {
            std::fprintf(stderr, "case %zu: %s\n", ci, err.c_str());
            return 1;
        }
        ecq::cuda::QLinear ql;
        if (!ql.load(m, *d, err)) {
            std::fprintf(stderr, "case %zu: %s\n", ci, err.c_str());
            return 1;
        }
        std::string theta_note = d->theta ? "file" : "none";
        if (const ecq::json::Value* tv = c.find("theta"); tv && tv->is_string()) {
            std::vector<float> th;
            if (!read_f32(tv->str, d->strides.size() * (d->in / 2), th, err) || !ql.set_theta(th, err)) {
                std::fprintf(stderr, "case %zu: %s\n", ci, err.c_str());
                return 1;
            }
            theta_note = "override";
        }
        // "cartridges": [.ecpl paths] stacked in order over the base (or the override) plate, as the engine does.
        if (const ecq::json::Value* cv = c.find("cartridges"); cv && cv->is_array() && !cv->items.empty()) {
            std::vector<ecq::Cartridge> stack(cv->items.size());
            std::vector<const std::vector<float>*> deltas;
            for (size_t k = 0; k < cv->items.size(); ++k) {
                if (!cv->items[k].is_string() || !ecq::read_cartridge(cv->items[k].str, m, stack[k], err)) {
                    std::fprintf(stderr, "case %zu: %s\n", ci, err.empty() ? "cartridge path is not a string" : err.c_str());
                    return 1;
                }
                if (auto it = stack[k].plates.find(mod); it != stack[k].plates.end()) deltas.push_back(&it->second.delta);
            }
            std::vector<float> th;
            std::vector<uint32_t> st;
            if (deltas.empty() || !ecq::stack_stages(ql.base_theta().data(), d->strides, d->in / 2, deltas, th, st, err) ||
                !ql.set_stages(th, st, err)) {
                std::fprintf(stderr, "case %zu: %s\n", ci, deltas.empty() ? "no cartridge carries this module" : err.c_str());
                return 1;
            }
            theta_note = "stack" + std::to_string(st.size());
        }
        float *dx = nullptr, *dy = nullptr;
        CK(cudaMalloc(reinterpret_cast<void**>(&dx), x.size() * sizeof(float)));
        CK(cudaMalloc(reinterpret_cast<void**>(&dy), nt * d->out * sizeof(float)));
        CK(cudaMemcpy(dx, x.data(), x.size() * sizeof(float), cudaMemcpyHostToDevice));
        CK(cudaMemset(dy, 0xFF, nt * d->out * sizeof(float)));  // NaN fill: an unwritten output cannot pass
        if (!ql.forward(dx, static_cast<uint32_t>(nt), dy, stream, err)) {
            std::fprintf(stderr, "case %zu: %s\n", ci, err.c_str());
            return 1;
        }
        CK(cudaStreamSynchronize(stream));
        std::vector<float> y(nt * d->out);
        CK(cudaMemcpy(y.data(), dy, y.size() * sizeof(float), cudaMemcpyDeviceToHost));
        std::ofstream yf(ypath, std::ios::binary);
        yf.write(reinterpret_cast<const char*>(y.data()), static_cast<std::streamsize>(y.size() * sizeof(float)));
        if (!yf) {
            std::fprintf(stderr, "case %zu: cannot write %s\n", ci, ypath.c_str());
            return 1;
        }

        float ms = 0.f;
        if (iters > 0) {
            for (int w = 0; w < 3; ++w) ql.forward(dx, static_cast<uint32_t>(nt), dy, stream, err);
            CK(cudaEventRecord(ev0, stream));
            for (uint64_t i = 0; i < iters; ++i) ql.forward(dx, static_cast<uint32_t>(nt), dy, stream, err);
            CK(cudaEventRecord(ev1, stream));
            CK(cudaEventSynchronize(ev1));
            CK(cudaEventElapsedTime(&ms, ev0, ev1));
            ms /= static_cast<float>(iters);
        }
        const double gbs = ms > 0 ? static_cast<double>(ql.weight_bytes()) / (ms * 1e-3) / 1e9 : 0.0;
        std::printf("case %2zu %-40s %db %6ux%-5u t=%-2llu plate=%-8s active=%d  %.4f ms/call  %.1f GB/s\n", ci,
                    mod.c_str(), static_cast<int>(d->bits), d->out, d->in, static_cast<unsigned long long>(nt),
                    theta_note.c_str(), ql.plate_active() ? 1 : 0, ms, gbs);
        std::fflush(stdout);
        cudaFree(dx);
        cudaFree(dy);
    }
    cudaEventDestroy(ev0);
    cudaEventDestroy(ev1);
    cudaStreamDestroy(stream);
    return 0;
}

struct GenArgs {
    std::string model, config, dump, json_out, logits_out;
    std::vector<std::string> ecpl, ecpl_refuse;
    std::vector<int32_t> ids, stop;
    uint32_t max_new = 32, ctx = 4096, chunk = 256, warmup = 1;
    bool all_logits = false, graph = true, ignore_eos = false, config_given = false, swap_test = false, kv_f32 = false;
};

bool parse_ids(const std::string& s, std::vector<int32_t>& out, std::string& err) {
    std::string cur;
    auto flush = [&]() {
        if (cur.empty()) return true;
        char* end = nullptr;
        const long v = std::strtol(cur.c_str(), &end, 10);
        if (*end || v < 0 || v > 0x7fffffffL) return (err = "bad token id " + cur), false;
        out.push_back(static_cast<int32_t>(v));
        cur.clear();
        return true;
    };
    for (char c : s) {
        if (c == ',' || c == ' ' || c == '\n' || c == '\r' || c == '\t') {
            if (!flush()) return false;
        } else {
            cur.push_back(c);
        }
    }
    return flush();
}

bool parse_gen(int argc, char** argv, GenArgs& a, std::string& err) {
    a.model = argv[2];
    for (int i = 3; i < argc; ++i) {
        const std::string k = argv[i];
        auto val = [&](std::string& out) {
            if (i + 1 >= argc) return (err = k + " needs a value"), false;
            out = argv[++i];
            return true;
        };
        auto u32 = [&](uint32_t& out) {
            std::string v;
            if (!val(v)) return false;
            char* end = nullptr;
            const unsigned long n = std::strtoul(v.c_str(), &end, 10);
            if (*end || v.empty() || n > 0xFFFFFFFFul) return (err = "bad number for " + k), false;
            out = static_cast<uint32_t>(n);
            return true;
        };
        std::string v;
        if (k == "--ids") {
            if (!val(v) || !parse_ids(v, a.ids, err)) return false;
        } else if (k == "--ids-file") {
            std::vector<char> raw;
            if (!val(v) || !read_file(v, raw, err) || !parse_ids(std::string(raw.begin(), raw.end()), a.ids, err))
                return false;
        } else if (k == "--config") {
            if (!val(a.config)) return false;
            a.config_given = true;
        } else if (k == "--dump") {
            if (!val(a.dump)) return false;
        } else if (k == "--json") {
            if (!val(a.json_out)) return false;
        } else if (k == "--max-new") {
            if (!u32(a.max_new)) return false;
        } else if (k == "--ctx") {
            if (!u32(a.ctx)) return false;
        } else if (k == "--chunk") {
            if (!u32(a.chunk)) return false;
        } else if (k == "--warmup") {
            if (!u32(a.warmup)) return false;
        } else if (k == "--all-logits") {
            a.all_logits = true;
        } else if (k == "--no-graph") {
            a.graph = false;
        } else if (k == "--stop") {
            if (!val(v) || !parse_ids(v, a.stop, err)) return false;
        } else if (k == "--ignore-eos") {
            a.ignore_eos = true;
        } else if (k == "--ecpl") {
            if (!val(v)) return false;
            a.ecpl.push_back(v);
        } else if (k == "--kv-f32") {
            a.kv_f32 = true;
        } else if (k == "--ecpl-refuse") {
            if (!val(v)) return false;
            a.ecpl_refuse.push_back(v);
        } else if (k == "--logits-out") {
            if (!val(a.logits_out)) return false;
        } else if (k == "--swap-test") {
            a.swap_test = true;
        } else {
            return (err = "unknown option " + k), false;
        }
    }
    if (a.ids.empty()) return (err = "give the prompt with --ids or --ids-file"), false;
    if (a.max_new == 0) return (err = "--max-new must be at least 1"), false;
    if (!a.config_given) {
        // The sidecar next to the model, if there is one; read_text_config checks its hash against the manifest.
        const std::filesystem::path p = std::filesystem::path(a.model).parent_path() / "config.json";
        if (std::filesystem::exists(p)) a.config = p.string();
    }
    return true;
}

double mib(uint64_t b) { return static_cast<double>(b) / (1024.0 * 1024.0); }

uint64_t device_used() {
    size_t fr = 0, tot = 0;
    if (cudaMemGetInfo(&fr, &tot) != cudaSuccess) return 0;
    return static_cast<uint64_t>(tot - fr);
}

// Greedy generation with the CUDA engine. --dump DIR writes per stage f32 rows (prefill tags, then dec_ tags for
// decode steps) and meta.json, in one untimed run; otherwise warmup runs precede one timed run.
int cmd_generate(int argc, char** argv) {
    using clock = std::chrono::steady_clock;
    GenArgs a;
    std::string err;
    if (!parse_gen(argc, argv, a, err)) {
        std::fprintf(stderr, "generate: %s\n", err.c_str());
        return 2;
    }
    cudaError_t ce = cudaFree(nullptr);  // create the context before the baseline reading
    if (ce != cudaSuccess) {
        std::fprintf(stderr, "%s\n", ecq::cuda::cuda_error("context", ce).c_str());
        return 1;
    }
    cudaDeviceProp prop{};
    cudaGetDeviceProperties(&prop, 0);
    size_t free0 = 0, total = 0;
    cudaMemGetInfo(&free0, &total);
    const uint64_t used0 = total - free0;

    const auto tl0 = clock::now();
    ecq::Model model;
    if (!model.open(a.model, err)) {
        std::fprintf(stderr, "open: %s\n", err.c_str());
        return 1;
    }
    ecq::cuda::TextConfig cfg;
    if (!ecq::cuda::read_text_config(model, a.config, cfg, err)) {
        std::fprintf(stderr, "config: %s\n", err.c_str());
        return 1;
    }
    ecq::cuda::EngineOptions opt;
    opt.max_ctx = a.ctx;
    opt.max_chunk = a.chunk;
    opt.all_logits = a.all_logits;
    opt.kv_f16 = !a.kv_f32;
    ecq::cuda::Engine eng;
    if (!eng.load(model, cfg, opt, err)) {
        std::fprintf(stderr, "load: %s\n", err.c_str());
        return 1;
    }
    const double load_s = std::chrono::duration<double>(clock::now() - tl0).count();
    const uint64_t used_load = device_used();
    uint64_t used_peak = used_load;
    std::fprintf(stderr, "loaded %u layers in %.1f s, engine allocations %.1f MiB; rope %s; eos %s\n", cfg.layers,
                 load_s, mib(eng.device_bytes()), cfg.rope_source.c_str(), cfg.eos_source.c_str());
    // Cartridges: the first replaces the stack, the rest stack on top in order (R_n(...R_1(x)))).
    double cart_s = 0.0;
    std::vector<long> cart_plates;
    auto apply_stack = [&]() {
        const auto tc = clock::now();
        cart_plates.clear();
        for (size_t i = 0; i < a.ecpl.size(); ++i) {
            const long n = i == 0 ? eng.load_cartridge(a.ecpl[i], err) : eng.add_cartridge(a.ecpl[i], err);
            if (n < 0) return false;
            cart_plates.push_back(n);
        }
        cart_s = std::chrono::duration<double>(clock::now() - tc).count();
        return true;
    };
    if (!apply_stack()) {
        std::fprintf(stderr, "cartridge: %s\n", err.c_str());
        return 1;
    }
    if (!a.ecpl.empty())
        std::fprintf(stderr, "cartridges %s, up to %u stages per module, applied in %.3f s\n", eng.cartridge_label().c_str(),
                     eng.max_stage_count(), cart_s);
    // --ecpl-refuse FILE: add_cartridge must fail on it and leave the stack above in place.
    std::string refusals = "[";
    for (const std::string& f : a.ecpl_refuse) {
        const std::string before = eng.cartridge_label();
        std::string why;
        if (eng.add_cartridge(f, why) >= 0) {
            std::fprintf(stderr, "cartridge %s was accepted but must be refused\n", f.c_str());
            return 1;
        }
        if (eng.cartridge_label() != before) {
            std::fprintf(stderr, "refused cartridge changed the stack to %s\n", eng.cartridge_label().c_str());
            return 1;
        }
        std::fprintf(stderr, "refused as expected: %s\n", why.c_str());
        refusals += (refusals.size() > 1 ? ", " : "") + jstr(std::filesystem::path(f).filename().string());
    }
    refusals += "]";
    const bool record = !a.logits_out.empty() || a.swap_test;
    std::vector<float> logits, row;

    ecq::cuda::DumpSink dump;
    const bool dumping = !a.dump.empty();
    if (dumping) {
        std::error_code ec;
        std::filesystem::create_directories(a.dump, ec);
        for (const auto& ent : std::filesystem::directory_iterator(a.dump, ec))
            if (ent.path().extension() == ".f32") std::filesystem::remove(ent.path(), ec);
        dump.dir = a.dump;
    }
    auto is_eos = [&](int32_t id) {
        if (a.ignore_eos) return false;
        return std::find(cfg.eos.begin(), cfg.eos.end(), id) != cfg.eos.end() ||
               std::find(a.stop.begin(), a.stop.end(), id) != a.stop.end();
    };

    // One full generation; the timed variant measures prefill (ids in, first greedy id on the host) and decode.
    std::vector<int32_t> out;
    double prefill_s = 0.0, decode_s = 0.0;
    uint32_t decode_steps = 0;
    auto run = [&](uint32_t max_new, bool with_dump) {
        out.clear();
        decode_steps = 0;
        if (!eng.reset(err)) return false;
        dump.prefix.clear();
        const auto t0 = clock::now();
        int32_t id = 0;
        if (!eng.prefill(a.ids, with_dump ? &dump : nullptr, err) || !eng.last_token(id, err)) return false;
        if (record) {
            logits.clear();
            if (!eng.last_logits(row, err)) return false;
            logits.insert(logits.end(), row.begin(), row.end());
        }
        const auto t1 = clock::now();
        prefill_s = std::chrono::duration<double>(t1 - t0).count();
        used_peak = std::max(used_peak, device_used());
        out.push_back(id);
        dump.prefix = "dec_";
        while (out.size() < max_new && !is_eos(id)) {
            if (!eng.decode_step(a.graph, with_dump ? &dump : nullptr, err) || !eng.last_token(id, err)) return false;
            if (record) {
                if (!eng.last_logits(row, err)) return false;
                logits.insert(logits.end(), row.begin(), row.end());
            }
            out.push_back(id);
            ++decode_steps;
        }
        decode_s = std::chrono::duration<double>(clock::now() - t1).count();
        used_peak = std::max(used_peak, device_used());
        return true;
    };

    if (!dumping)
        for (uint32_t w = 0; w < a.warmup; ++w)
            if (!run(std::min<uint32_t>(a.max_new, 8), false)) {
                std::fprintf(stderr, "warmup: %s\n", err.c_str());
                return 1;
            }
    if (!run(a.max_new, dumping)) {
        std::fprintf(stderr, "generate: %s\n", err.c_str());
        return 1;
    }

    const double prompt_tps = static_cast<double>(a.ids.size()) / prefill_s;
    const double decode_tps0 = decode_steps ? static_cast<double>(decode_steps) / decode_s : 0.0;
    auto write_f32 = [&](const std::string& path, const std::vector<float>& v) {
        std::ofstream f(path, std::ios::binary);
        f.write(reinterpret_cast<const char*>(v.data()), static_cast<std::streamsize>(v.size() * sizeof(float)));
        if (!f) return (err = "cannot write " + path), false;
        return true;
    };
    if (!a.logits_out.empty() && !write_f32(a.logits_out, logits)) {
        std::fprintf(stderr, "%s\n", err.c_str());
        return 1;
    }
    // Revolver check: the same prompt after clear_cartridges, then after loading the same stack again. Logits are
    // compared bit for bit with memcmp; the cleared run is written beside --logits-out for the base comparison.
    std::string swap_js;
    if (a.swap_test) {
        const std::vector<int32_t> ids_stack = out;
        const double keep_prefill = prefill_s, keep_decode = decode_s, keep_cart = cart_s;
        const uint32_t keep_steps = decode_steps;
        const std::vector<float> lg_stack = logits;
        const std::string label = eng.cartridge_label();
        if (eng.clear_cartridges(err) < 0 || !run(a.max_new, false)) {
            std::fprintf(stderr, "swap test clear: %s\n", err.c_str());
            return 1;
        }
        const std::vector<int32_t> ids_clear = out;
        if (!a.logits_out.empty() && !write_f32(a.logits_out + ".clear", logits)) {
            std::fprintf(stderr, "%s\n", err.c_str());
            return 1;
        }
        const std::string label_clear = eng.cartridge_label();
        if (!apply_stack() || !run(a.max_new, false)) {
            std::fprintf(stderr, "swap test reload: %s\n", err.c_str());
            return 1;
        }
        const bool same_ids = out == ids_stack;
        const bool same_bits = logits.size() == lg_stack.size() &&
                               std::memcmp(logits.data(), lg_stack.data(), logits.size() * sizeof(float)) == 0;
        swap_js = ",\n  \"swap_test\": {\"stack\": " + jstr(label) + ", \"after_clear\": " + jstr(label_clear) +
                  ", \"cleared_generated\": " + jids(ids_clear) +
                  ", \"reload_same_ids\": " + (same_ids ? "true" : "false") +
                  ", \"reload_same_logit_bits\": " + (same_bits ? "true" : "false") +
                  ", \"reload_s\": " + std::to_string(cart_s) + "}";
        out = ids_stack;
        prefill_s = keep_prefill;
        decode_s = keep_decode;
        decode_steps = keep_steps;
        cart_s = keep_cart;
    }
    const double decode_tps = decode_tps0;
    std::ostringstream js;
    js << "{\n  \"device\": " << jstr(prop.name) << ",\n  \"model_fingerprint\": " << jstr(model.fingerprint_hex())
       << ",\n  \"rope_source\": " << jstr(cfg.rope_source) << ",\n  \"rope_theta\": " << cfg.rope_theta
       << ",\n  \"rotary_dim\": " << cfg.rot_dim << ",\n  \"eos_source\": " << jstr(cfg.eos_source)
       << ",\n  \"stop_ids\": " << jids(a.stop) << ",\n  \"cartridges\": " << jstr(a.ecpl.empty() ? "none" : eng.cartridge_label())
       << ",\n  \"cartridge_files\": " << a.ecpl.size() << ",\n  \"refused\": " << refusals << ",\n  \"max_stages\": " << eng.max_stage_count()
       << ",\n  \"cartridge_apply_s\": " << cart_s << ",\n  \"logits_recorded\": " << (record ? "true" : "false")
       << ",\n  \"cuda_graph\": " << (a.graph && !dumping ? "true" : "false")
       << ",\n  \"dump_run\": " << (dumping ? "true" : "false") << ",\n  \"max_chunk\": " << a.chunk
       << ",\n  \"max_ctx\": " << a.ctx << ",\n  \"kv_cache\": " << (a.kv_f32 ? "\"f32\"" : "\"f16\"") << ",\n  \"prompt_tokens\": " << a.ids.size() << ",\n  \"generated\": [";
    for (size_t i = 0; i < out.size(); ++i) js << (i ? ", " : "") << out[i];
    js << "],\n  \"stopped_on_eos\": " << (!out.empty() && is_eos(out.back()) ? "true" : "false")
       << ",\n  \"load_s\": " << load_s << ",\n  \"prefill_s\": " << prefill_s
       << ",\n  \"prompt_tok_s\": " << prompt_tps << ",\n  \"decode_steps\": " << decode_steps
       << ",\n  \"decode_s\": " << decode_s << ",\n  \"decode_tok_s\": " << decode_tps
       << ",\n  \"engine_device_mib\": " << mib(eng.device_bytes())
       << ",\n  \"weight_mib\": " << mib(eng.weight_bytes())
       << ",\n  \"device_total_mib\": " << mib(total) << ",\n  \"device_used_baseline_mib\": " << mib(used0)
       << ",\n  \"device_used_after_load_mib\": " << mib(used_load)
       << ",\n  \"device_used_peak_mib\": " << mib(used_peak)
       << ",\n  \"process_peak_mib\": " << mib(used_peak - used0) << swap_js << "\n}\n";
    std::fputs(js.str().c_str(), stdout);
    if (!a.json_out.empty()) {
        std::ofstream f(a.json_out, std::ios::binary);
        f << js.str();
        if (!f) {
            std::fprintf(stderr, "cannot write %s\n", a.json_out.c_str());
            return 1;
        }
    }
    if (dumping) {
        std::ofstream f(a.dump + "/meta.json", std::ios::binary);
        f << "{\"prompt_tokens\": " << a.ids.size() << ", \"hidden\": " << cfg.hidden << ", \"vocab\": " << cfg.vocab
          << ", \"layers\": " << cfg.layers << ", \"all_logits\": " << (a.all_logits ? "true" : "false")
          << ", \"max_chunk\": " << a.chunk << ", \"generated\": [";
        for (size_t i = 0; i < out.size(); ++i) f << (i ? ", " : "") << out[i];
        f << "]}\n";
    }
    return 0;
}

}  // namespace

int main(int argc, char** argv) {
    if (argc == 3 && std::string(argv[1]) == "info") return cmd_info(argv[2]);
    if (argc == 3 && std::string(argv[1]) == "qlinear") return cmd_qlinear(argv[2]);
    if (argc >= 3 && std::string(argv[1]) == "generate") return cmd_generate(argc, argv);
    if (argc >= 4 && std::string(argv[1]) == "ecpl") return cmd_ecpl(argc, argv);
    std::fprintf(stderr, "usage: ecq_cuda info MODEL.ecqf | ecq_cuda qlinear JOB.json | ecq_cuda ecpl MODEL.ecqf FILE.ecpl... |\n"
                         "       ecq_cuda generate MODEL.ecqf (--ids A,B,C | --ids-file FILE) [--max-new N] [--ctx N] [--chunk N]\n"
                         "           [--warmup N] [--config config.json] [--dump DIR] [--all-logits] [--no-graph]\n"
                         "           [--stop IDS] [--ignore-eos] [--json OUT] [--kv-f32] [--ecpl FILE]... [--ecpl-refuse FILE]... [--logits-out FILE] [--swap-test]\n");
    return 2;
}
