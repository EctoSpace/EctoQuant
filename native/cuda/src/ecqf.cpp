#include "ecqf.h"

#include <algorithm>
#include <cstring>

#include "sha256.h"

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace ecq {

// ------------------------------------------------------------------------------------------------ file mapping

#ifdef _WIN32

static std::wstring widen(const std::string& s) {
    if (s.empty()) return std::wstring();
    int n = MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, s.data(), static_cast<int>(s.size()), nullptr, 0);
    if (n <= 0) return std::wstring();
    std::wstring w(static_cast<size_t>(n), L'\0');
    MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, s.data(), static_cast<int>(s.size()), w.data(), n);
    return w;
}

MappedFile::~MappedFile() {
    if (data_) UnmapViewOfFile(data_);
    if (mapping_) CloseHandle(mapping_);
    if (file_ && file_ != INVALID_HANDLE_VALUE) CloseHandle(file_);
}

bool MappedFile::open(const std::string& path, std::string& err) {
    std::wstring wpath = widen(path);
    if (wpath.empty()) {
        err = "path is empty or not valid UTF-8";
        return false;
    }
    HANDLE f = CreateFileW(wpath.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING,
                           FILE_ATTRIBUTE_NORMAL | FILE_FLAG_RANDOM_ACCESS, nullptr);
    if (f == INVALID_HANDLE_VALUE) {
        err = "cannot open " + path + " (Win32 error " + std::to_string(GetLastError()) + ")";
        return false;
    }
    file_ = f;
    LARGE_INTEGER sz;
    if (!GetFileSizeEx(f, &sz) || sz.QuadPart <= 0) {
        err = "cannot size " + path;
        return false;
    }
    size_ = static_cast<uint64_t>(sz.QuadPart);
    HANDLE m = CreateFileMappingW(f, nullptr, PAGE_READONLY, 0, 0, nullptr);
    if (!m) {
        err = "CreateFileMapping failed (Win32 error " + std::to_string(GetLastError()) + ")";
        return false;
    }
    mapping_ = m;
    void* v = MapViewOfFile(m, FILE_MAP_READ, 0, 0, 0);
    if (!v) {
        err = "MapViewOfFile failed (Win32 error " + std::to_string(GetLastError()) + ")";
        return false;
    }
    data_ = static_cast<const uint8_t*>(v);
    return true;
}

#else

MappedFile::~MappedFile() {
    if (data_) munmap(const_cast<uint8_t*>(data_), size_);
    if (fd_ >= 0) close(fd_);
}

bool MappedFile::open(const std::string& path, std::string& err) {
    fd_ = ::open(path.c_str(), O_RDONLY);
    if (fd_ < 0) {
        err = "cannot open " + path;
        return false;
    }
    struct stat st;
    if (fstat(fd_, &st) != 0 || st.st_size <= 0) {
        err = "cannot size " + path;
        return false;
    }
    size_ = static_cast<uint64_t>(st.st_size);
    void* v = mmap(nullptr, size_, PROT_READ, MAP_SHARED, fd_, 0);
    if (v == MAP_FAILED) {
        err = "mmap failed for " + path;
        return false;
    }
    data_ = static_cast<const uint8_t*>(v);
    return true;
}

#endif

// ------------------------------------------------------------------------------------------------ dtypes

const char* dtype_name(DType d) {
    switch (d) {
        case DType::U32: return "u32";
        case DType::I32: return "i32";
        case DType::F16: return "f16";
        case DType::BF16: return "bf16";
        case DType::F32: return "f32";
        case DType::I8: return "i8";
        case DType::U8: return "u8";
    }
    return "?";
}

size_t dtype_size(DType d) {
    switch (d) {
        case DType::U32:
        case DType::I32:
        case DType::F32: return 4;
        case DType::F16:
        case DType::BF16: return 2;
        case DType::I8:
        case DType::U8: return 1;
    }
    return 0;
}

static bool parse_dtype(const std::string& s, DType& d) {
    static const std::pair<const char*, DType> table[] = {{"u32", DType::U32}, {"i32", DType::I32},
                                                          {"f16", DType::F16}, {"bf16", DType::BF16},
                                                          {"f32", DType::F32}, {"i8", DType::I8},
                                                          {"u8", DType::U8}};
    for (const auto& e : table)
        if (s == e.first) {
            d = e.second;
            return true;
        }
    return false;
}

// ------------------------------------------------------------------------------------------------ canonical table

// Python json.dumps string encoding with the default ensure_ascii=True: non-ASCII becomes \uXXXX (UTF-16 units).
static bool canon_string(const std::string& s, std::string& out) {
    static const char* hexd = "0123456789abcdef";
    auto u16 = [&](uint32_t u) {
        out += "\\u";
        for (int k = 12; k >= 0; k -= 4) out.push_back(hexd[(u >> k) & 15]);
    };
    out.push_back('"');
    for (size_t i = 0; i < s.size();) {
        unsigned char c = static_cast<unsigned char>(s[i]);
        if (c < 0x80) {
            switch (c) {
                case '"': out += "\\\""; break;
                case '\\': out += "\\\\"; break;
                case '\n': out += "\\n"; break;
                case '\r': out += "\\r"; break;
                case '\t': out += "\\t"; break;
                case '\b': out += "\\b"; break;
                case '\f': out += "\\f"; break;
                default:
                    if (c < 0x20) u16(c);
                    else out.push_back(static_cast<char>(c));
            }
            ++i;
            continue;
        }
        int len = (c >> 5) == 6 ? 2 : (c >> 4) == 14 ? 3 : (c >> 3) == 30 ? 4 : 0;
        if (len == 0 || i + len > s.size()) return false;
        uint32_t cp = c & (0x7F >> len);
        for (int k = 1; k < len; ++k) {
            unsigned char cc = static_cast<unsigned char>(s[i + k]);
            if ((cc >> 6) != 2) return false;
            cp = (cp << 6) | (cc & 0x3F);
        }
        if (cp >= 0x10000) {
            cp -= 0x10000;
            u16(0xD800 + (cp >> 10));
            u16(0xDC00 + (cp & 0x3FF));
        } else {
            u16(cp);
        }
        i += len;
    }
    out.push_back('"');
    return true;
}

// json.dumps(manifest["tensors"], sort_keys=True, separators=(",", ":")) for a table whose entries hold only
// strings, integers and integer arrays, as spec section 3 requires.
static bool canonical_table(const json::Value& tensors, std::string& out, std::string& err) {
    std::vector<const std::pair<std::string, json::Value>*> rows;
    for (const auto& m : tensors.members) rows.push_back(&m);
    std::sort(rows.begin(), rows.end(), [](auto* a, auto* b) { return a->first < b->first; });
    out.push_back('{');
    bool first_row = true;
    for (auto* row : rows) {
        if (!first_row) out.push_back(',');
        first_row = false;
        if (!canon_string(row->first, out)) return (err = "tensor name is not UTF-8: " + row->first), false;
        out.push_back(':');
        const json::Value& e = row->second;
        if (!e.is_object()) return (err = "tensor entry is not an object: " + row->first), false;
        std::vector<const std::pair<std::string, json::Value>*> fields;
        for (const auto& f : e.members) fields.push_back(&f);
        std::sort(fields.begin(), fields.end(), [](auto* a, auto* b) { return a->first < b->first; });
        out.push_back('{');
        bool first_field = true;
        for (auto* f : fields) {
            if (!first_field) out.push_back(',');
            first_field = false;
            if (!canon_string(f->first, out)) return (err = "field name is not UTF-8"), false;
            out.push_back(':');
            const json::Value& v = f->second;
            if (v.is_string()) {
                if (!canon_string(v.str, out)) return (err = "field value is not UTF-8"), false;
            } else if (v.is_number() && v.is_int) {
                out += std::to_string(v.integer);
            } else if (v.is_array()) {
                out.push_back('[');
                for (size_t k = 0; k < v.items.size(); ++k) {
                    if (k) out.push_back(',');
                    if (!v.items[k].is_number() || !v.items[k].is_int)
                        return (err = "non-integer shape in tensor " + row->first), false;
                    out += std::to_string(v.items[k].integer);
                }
                out.push_back(']');
            } else {
                return (err = "unexpected value type in tensor " + row->first + "." + f->first), false;
            }
        }
        out.push_back('}');
    }
    out.push_back('}');
    return true;
}

// ------------------------------------------------------------------------------------------------ Model

static uint16_t rd16(const uint8_t* p) { uint16_t v; std::memcpy(&v, p, 2); return v; }
static uint32_t rd32(const uint8_t* p) { uint32_t v; std::memcpy(&v, p, 4); return v; }
static uint64_t rd64(const uint8_t* p) { uint64_t v; std::memcpy(&v, p, 8); return v; }

bool Model::parse_header(std::string& err) {
    const uint8_t* p = file_.data();
    if (file_.size() < 128) return (err = "file shorter than the 128-byte header"), false;
    if (std::memcmp(p, "ECQF", 4) != 0) return (err = "bad magic (expected ECQF)"), false;
    EcqfHeader& h = header_;
    h.version_major = rd16(p + 4);
    h.version_minor = rd16(p + 6);
    h.alignment = rd32(p + 8);
    h.flags = rd32(p + 12);
    h.tensor_count = rd64(p + 16);
    h.data_offset = rd64(p + 24);
    h.data_end = rd64(p + 32);
    h.manifest_offset = rd64(p + 40);
    h.manifest_nbytes = rd64(p + 48);
    h.file_size = rd64(p + 56);
    std::memcpy(h.table_sha256.data(), p + 64, 32);
    std::memcpy(h.manifest_sha256.data(), p + 96, 32);
    if (h.version_major != 1) return (err = "unsupported major version " + std::to_string(h.version_major)), false;
    if (h.alignment != 128) return (err = "alignment is not 128"), false;
    if (h.data_offset != 128) return (err = "data offset is not 128"), false;
    if (h.data_end % 128 || h.data_end < h.data_offset) return (err = "data end is not 128-aligned"), false;
    if (h.manifest_offset != h.data_end) return (err = "manifest offset differs from data end"), false;
    if (h.file_size != file_.size())
        return (err = "header file size " + std::to_string(h.file_size) + " differs from actual " +
                      std::to_string(file_.size())), false;
    if (h.manifest_nbytes == 0 || h.manifest_offset + h.manifest_nbytes > h.file_size)
        return (err = "manifest trailer outside the file"), false;
    const uint8_t* mp = p + h.manifest_offset;
    auto digest = sha256(mp, h.manifest_nbytes);
    if (digest != h.manifest_sha256)
        return (err = "manifest SHA-256 mismatch: header " + hex(h.manifest_sha256.data(), 32) + ", trailer " +
                      hex(digest.data(), 32)), false;
    if (!json::parse(reinterpret_cast<const char*>(mp), h.manifest_nbytes, manifest_, err)) return false;
    if (!manifest_.is_object()) return (err = "manifest is not a JSON object"), false;
    return true;
}

bool Model::parse_tensors(std::string& err) {
    const json::Value* t = manifest_.find("tensors");
    if (!t || !t->is_object()) return (err = "manifest has no tensors object"), false;
    if (t->members.size() != header_.tensor_count)
        return (err = "tensor count " + std::to_string(t->members.size()) + " differs from header " +
                      std::to_string(header_.tensor_count)), false;
    std::string canon;
    if (!canonical_table(*t, canon, err)) return false;
    auto digest = sha256(reinterpret_cast<const uint8_t*>(canon.data()), canon.size());
    if (digest != header_.table_sha256)
        return (err = "tensor table SHA-256 mismatch: header " + hex(header_.table_sha256.data(), 32) +
                      ", canonical table " + hex(digest.data(), 32)), false;
    for (const auto& [name, e] : t->members) {
        TensorInfo ti;
        ti.name = name;
        std::string dt;
        if (!json::get_string(e, "dtype", dt, err)) return (err += " in tensor " + name), false;
        if (!parse_dtype(dt, ti.dtype)) return (err = "unknown dtype " + dt + " in tensor " + name), false;
        if (!json::get_u64(e, "offset", ti.offset, err) || !json::get_u64(e, "nbytes", ti.nbytes, err))
            return (err += " in tensor " + name), false;
        const json::Value* sh = e.find("shape");
        if (!sh || !sh->is_array()) return (err = "tensor " + name + " has no shape"), false;
        uint64_t count = 1;
        for (const auto& d : sh->items) {
            if (!d.is_number() || !d.is_int || d.integer < 0) return (err = "bad shape in tensor " + name), false;
            ti.shape.push_back(static_cast<uint64_t>(d.integer));
            count *= static_cast<uint64_t>(d.integer);
        }
        if (ti.offset % 128 || ti.offset < 128) return (err = "tensor " + name + " offset not 128-aligned"), false;
        if (ti.nbytes != count * dtype_size(ti.dtype)) return (err = "tensor " + name + " nbytes != shape size"), false;
        if (ti.offset + ti.nbytes > header_.data_end) return (err = "tensor " + name + " runs past data end"), false;
        tensors_.emplace(name, std::move(ti));
    }
    std::vector<const TensorInfo*> by_off;
    for (const auto& kv : tensors_) by_off.push_back(&kv.second);
    std::sort(by_off.begin(), by_off.end(), [](auto* a, auto* b) { return a->offset < b->offset; });
    for (size_t i = 1; i < by_off.size(); ++i)
        if (by_off[i - 1]->offset + by_off[i - 1]->nbytes > by_off[i]->offset)
            return (err = "tensors overlap: " + by_off[i - 1]->name + " and " + by_off[i]->name), false;
    return true;
}

bool Model::parse_geometry(std::string& err) {
    const json::Value* tc = manifest_.find("text_config");
    if (!tc || !tc->is_object()) return (err = "manifest has no text_config"), false;
    ModelGeometry& g = geometry_;
    if (!json::get_u64(*tc, "num_hidden_layers", g.num_layers, err) || !json::get_u64(*tc, "hidden_size", g.hidden, err) ||
        !json::get_u64(*tc, "vocab_size", g.vocab, err))
        return (err += " (text_config)"), false;
    auto opt = [&](const char* k, uint64_t& v) {
        std::string ignore;
        if (!json::get_u64(*tc, k, v, ignore)) v = 0;
    };
    opt("intermediate_size", g.intermediate);
    opt("num_attention_heads", g.heads);
    opt("num_key_value_heads", g.kv_heads);
    opt("head_dim", g.head_dim);
    if (const json::Value* lt = tc->find("layer_types"); lt && lt->is_array()) {
        if (lt->items.size() != g.num_layers)
            return (err = "text_config.layer_types has " + std::to_string(lt->items.size()) + " entries for " +
                          std::to_string(g.num_layers) + " layers"), false;
        for (const auto& v : lt->items) {
            if (!v.is_string()) return (err = "text_config.layer_types entry is not a string"), false;
            g.layer_types[v.str] += 1;
        }
    }
    return true;
}

bool Model::parse_modules(std::string& err) {
    const json::Value* mods = manifest_.find("modules");
    if (!mods || !mods->is_object()) return (err = "manifest has no modules object"), false;
    auto need = [&](const json::Value& m, const std::string& mname, const char* key, const TensorInfo*& out) {
        std::string tname;
        if (!json::get_string(m, key, tname, err)) return (err += " in module " + mname), false;
        out = tensor(tname);
        if (!out) return (err = "module " + mname + " names missing tensor " + tname), false;
        return true;
    };
    for (const auto& [name, m] : mods->members) {
        std::string type;
        if (!json::get_string(m, "type", type, err)) return (err += " in module " + name), false;
        module_types_[type] += 1;
        if (type != "qlinear") continue;
        QLinearDesc d;
        d.name = name;
        uint64_t out = 0, in = 0, bits = 0, gs = 0, bs = 0, seed = 0;
        if (!json::get_u64(m, "out", out, err) || !json::get_u64(m, "in", in, err) ||
            !json::get_u64(m, "bits", bits, err) || !json::get_u64(m, "group_size", gs, err) ||
            !json::get_u64(m, "block_size", bs, err) || !json::get_u64(m, "rademacher_seed", seed, err))
            return (err += " in module " + name), false;
        if (out == 0 || in == 0 || out > 0xFFFFFFFFull || in > 0xFFFFFFFFull || seed > 0xFFFFFFFFull)
            return (err = "module " + name + " has out-of-range geometry"), false;
        d.out = static_cast<uint32_t>(out);
        d.in = static_cast<uint32_t>(in);
        d.bits = static_cast<uint32_t>(bits);
        d.group_size = static_cast<uint32_t>(gs);
        d.block_size = static_cast<uint32_t>(bs);
        d.seed = static_cast<uint32_t>(seed);
        if (const json::Value* l = m.find("layer"); l && l->is_number() && l->is_int) d.layer = l->integer;
        if (d.bits != 3 && d.bits != 4) return (err = "module " + name + " has bits " + std::to_string(bits)), false;
        if (d.in % 32) return (err = "module " + name + ": in is not a multiple of 32"), false;
        if (d.group_size == 0 || d.in % d.group_size) return (err = "module " + name + ": in % group_size != 0"), false;
        if (d.block_size == 0 || (d.block_size & (d.block_size - 1)) || d.in % d.block_size)
            return (err = "module " + name + ": block_size is not a power of two dividing in"), false;
        const json::Value* st = m.find("phase_strides");
        if (!st || !st->is_array()) return (err = "module " + name + " has no phase_strides"), false;
        for (const auto& s : st->items) {
            if (!s.is_number() || !s.is_int || s.integer <= 0) return (err = "bad stride in module " + name), false;
            d.strides.push_back(static_cast<uint32_t>(s.integer));
        }
        if (!need(m, name, "qweight", d.qweight) || !need(m, name, "scales", d.scales) ||
            !need(m, name, "zeros", d.zeros))
            return false;
        const json::Value* th = m.find("phase_theta");
        if (th && th->is_string()) {
            d.theta = tensor(th->str);
            if (!d.theta) return (err = "module " + name + " names missing theta " + th->str), false;
            if (d.theta->dtype != DType::F32 || d.theta->shape.size() != 2 || d.theta->shape[0] != d.strides.size() ||
                d.theta->shape[1] != d.in / 2)
                return (err = "module " + name + ": phase_theta is not f32 [S, in/2]"), false;
        } else if (th && !th->is_null()) {
            return (err = "module " + name + ": phase_theta is neither a name nor null"), false;
        }
        std::string sname = "rademacher." + std::to_string(d.in) + "." + std::to_string(d.seed);
        d.signs = tensor(sname);
        if (!d.signs) return (err = "module " + name + " needs missing sign mask " + sname), false;
        if (d.signs->dtype != DType::U8 || d.signs->nbytes < (d.in + 7) / 8)
            return (err = "sign mask " + sname + " is not u8 [ceil(in/8)]"), false;
        const TensorInfo* q = d.qweight;
        if (q->dtype != DType::U32 || q->shape.size() != 2 || q->shape[0] != d.out || q->shape[1] != d.words_per_row())
            return (err = "module " + name + ": qweight is not u32 [out, " + std::to_string(d.words_per_row()) + "]"),
                   false;
        for (const TensorInfo* sz : {d.scales, d.zeros})
            if (sz->dtype != DType::F16 || sz->shape.size() != 2 || sz->shape[0] != d.out ||
                sz->shape[1] != d.in / d.group_size)
                return (err = "module " + name + ": " + sz->name + " is not f16 [out, in/group_size]"), false;
        qlinear_index_[name] = qlinears_.size();
        qlinears_.push_back(std::move(d));
    }
    return true;
}

bool Model::open(const std::string& path, std::string& err) {
    if (!file_.open(path, err)) return false;
    return parse_header(err) && parse_tensors(err) && parse_geometry(err) && parse_modules(err);
}

const TensorInfo* Model::tensor(const std::string& name) const {
    auto it = tensors_.find(name);
    return it == tensors_.end() ? nullptr : &it->second;
}

const QLinearDesc* Model::qlinear(const std::string& name) const {
    auto it = qlinear_index_.find(name);
    return it == qlinear_index_.end() ? nullptr : &qlinears_[it->second];
}

std::string Model::fingerprint_hex() const { return hex(header_.table_sha256.data(), 32); }

}  // namespace ecq
