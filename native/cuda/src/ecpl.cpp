#include "ecpl.h"

#include <algorithm>
#include <array>
#include <cstring>
#include <fstream>

#include "json.h"
#include "sha256.h"

namespace ecq {

namespace {

constexpr size_t kHeader = 128;

const std::array<uint32_t, 256>& crc_table() {
    static const std::array<uint32_t, 256> t = [] {
        std::array<uint32_t, 256> r{};
        for (uint32_t i = 0; i < 256; ++i) {
            uint32_t c = i;
            for (int k = 0; k < 8; ++k) c = (c & 1u) ? 0xEDB88320u ^ (c >> 1) : c >> 1;
            r[i] = c;
        }
        return r;
    }();
    return t;
}

// ---------------------------------------------------------------- inflate (RFC 1951), canonical Huffman decoding

struct BitReader {
    const uint8_t* p;
    size_t n;
    size_t pos = 0;
    uint64_t buf = 0;
    int cnt = 0;
    bool bad = false;

    uint32_t get(int need) {
        while (cnt < need) {
            if (pos >= n) {
                bad = true;
                return 0;
            }
            buf |= static_cast<uint64_t>(p[pos++]) << cnt;
            cnt += 8;
        }
        const uint32_t v = static_cast<uint32_t>(buf & ((1ull << need) - 1));
        buf >>= need;
        cnt -= need;
        return v;
    }
    void align() {  // drop the rest of the current byte; whole bytes are never buffered ahead
        buf = 0;
        cnt = 0;
    }
};

constexpr int kMaxBits = 15;

struct Huffman {
    uint16_t count[kMaxBits + 1] = {};
    uint16_t symbol[288] = {};
};

// 0 for a complete code, > 0 incomplete, < 0 oversubscribed.
int build(Huffman& h, const uint8_t* length, int n) {
    std::memset(h.count, 0, sizeof(h.count));
    for (int s = 0; s < n; ++s) h.count[length[s]]++;
    if (h.count[0] == n) return 0;
    int left = 1;
    for (int len = 1; len <= kMaxBits; ++len) {
        left <<= 1;
        left -= h.count[len];
        if (left < 0) return left;
    }
    uint16_t offs[kMaxBits + 1];
    offs[1] = 0;
    for (int len = 1; len < kMaxBits; ++len) offs[len + 1] = static_cast<uint16_t>(offs[len] + h.count[len]);
    for (int s = 0; s < n; ++s)
        if (length[s] != 0) h.symbol[offs[length[s]]++] = static_cast<uint16_t>(s);
    return left;
}

int decode(BitReader& br, const Huffman& h) {
    int code = 0, first = 0, index = 0;
    for (int len = 1; len <= kMaxBits; ++len) {
        code |= static_cast<int>(br.get(1));
        if (br.bad) return -1;
        const int count = h.count[len];
        if (code - count < first) return h.symbol[index + (code - first)];
        index += count;
        first += count;
        first <<= 1;
        code <<= 1;
    }
    return -1;
}

constexpr uint16_t kLenBase[29] = {3,  4,  5,  6,  7,  8,  9,  10, 11,  13,  15,  17,  19,  23, 27,
                                   31, 35, 43, 51, 59, 67, 83, 99, 115, 131, 163, 195, 227, 258};
constexpr uint8_t kLenExtra[29] = {0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0};
constexpr uint16_t kDistBase[30] = {1,   2,   3,   4,   5,   7,    9,    13,   17,   25,   33,   49,   65,    97,    129,
                                    193, 257, 385, 513, 769, 1025, 1537, 2049, 3073, 4097, 6145, 8193, 12289, 16385, 24577};
constexpr uint8_t kDistExtra[30] = {0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12, 12, 13, 13};

bool codes(BitReader& br, const Huffman& lit, const Huffman& dist, size_t expect, std::vector<uint8_t>& out,
           std::string& err) {
    for (;;) {
        const int sym = decode(br, lit);
        if (sym < 0) return (err = "deflate: bad literal or length code"), false;
        if (sym < 256) {
            if (out.size() >= expect) return (err = "deflate: output longer than the header says"), false;
            out.push_back(static_cast<uint8_t>(sym));
            continue;
        }
        if (sym == 256) return true;
        const int li = sym - 257;
        if (li >= 29) return (err = "deflate: bad length symbol"), false;
        const size_t len = kLenBase[li] + br.get(kLenExtra[li]);
        const int ds = decode(br, dist);
        if (ds < 0 || ds >= 30) return (err = "deflate: bad distance code"), false;
        const size_t d = kDistBase[ds] + br.get(kDistExtra[ds]);
        if (br.bad) return (err = "deflate: stream ends inside a block"), false;
        if (d > out.size()) return (err = "deflate: distance reaches before the start"), false;
        if (out.size() + len > expect) return (err = "deflate: output longer than the header says"), false;
        const size_t from = out.size() - d;
        for (size_t k = 0; k < len; ++k) out.push_back(out[from + k]);
    }
}

bool fixed_block(BitReader& br, size_t expect, std::vector<uint8_t>& out, std::string& err) {
    static Huffman lit, dist;
    static const bool ready = [] {
        uint8_t l[288];
        for (int s = 0; s < 144; ++s) l[s] = 8;
        for (int s = 144; s < 256; ++s) l[s] = 9;
        for (int s = 256; s < 280; ++s) l[s] = 7;
        for (int s = 280; s < 288; ++s) l[s] = 8;
        build(lit, l, 288);
        for (int s = 0; s < 30; ++s) l[s] = 5;
        build(dist, l, 30);
        return true;
    }();
    (void)ready;
    return codes(br, lit, dist, expect, out, err);
}

bool dynamic_block(BitReader& br, size_t expect, std::vector<uint8_t>& out, std::string& err) {
    static const uint8_t order[19] = {16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15};
    const int nlen = static_cast<int>(br.get(5)) + 257;
    const int ndist = static_cast<int>(br.get(5)) + 1;
    const int ncode = static_cast<int>(br.get(4)) + 4;
    if (br.bad) return (err = "deflate: truncated block header"), false;
    if (nlen > 286 || ndist > 30) return (err = "deflate: too many length or distance codes"), false;
    uint8_t lengths[320] = {};
    for (int i = 0; i < ncode; ++i) lengths[order[i]] = static_cast<uint8_t>(br.get(3));
    Huffman lencode, distcode;
    if (build(lencode, lengths, 19) != 0) return (err = "deflate: incomplete code length code"), false;
    int idx = 0;
    while (idx < nlen + ndist) {
        int sym = decode(br, lencode);
        if (sym < 0) return (err = "deflate: bad code length code"), false;
        if (sym < 16) {
            lengths[idx++] = static_cast<uint8_t>(sym);
            continue;
        }
        uint8_t val = 0;
        int rep;
        if (sym == 16) {
            if (idx == 0) return (err = "deflate: repeat with no previous length"), false;
            val = lengths[idx - 1];
            rep = 3 + static_cast<int>(br.get(2));
        } else if (sym == 17) {
            rep = 3 + static_cast<int>(br.get(3));
        } else {
            rep = 11 + static_cast<int>(br.get(7));
        }
        if (idx + rep > nlen + ndist) return (err = "deflate: code lengths overrun"), false;
        while (rep--) lengths[idx++] = val;
    }
    if (br.bad) return (err = "deflate: truncated code lengths"), false;
    if (lengths[256] == 0) return (err = "deflate: no end of block code"), false;
    int r = build(lencode, lengths, nlen);
    if (r < 0 || (r > 0 && nlen - lencode.count[0] != 1)) return (err = "deflate: bad literal/length code"), false;
    r = build(distcode, lengths + nlen, ndist);
    if (r < 0 || (r > 0 && ndist - distcode.count[0] != 1)) return (err = "deflate: bad distance code"), false;
    return codes(br, lencode, distcode, expect, out, err);
}

template <typename T>
T rd_le(const uint8_t* p) {
    T v;
    std::memcpy(&v, p, sizeof(T));
    return v;
}

std::string stem_of(const std::string& path) {
    const size_t slash = path.find_last_of("/\\");
    std::string f = slash == std::string::npos ? path : path.substr(slash + 1);
    const size_t dot = f.rfind('.');
    return dot == std::string::npos ? f : f.substr(0, dot);
}

}  // namespace

uint32_t crc32(const uint8_t* data, size_t n, uint32_t crc) {
    const auto& t = crc_table();
    crc = ~crc;
    for (size_t i = 0; i < n; ++i) crc = t[(crc ^ data[i]) & 0xFFu] ^ (crc >> 8);
    return ~crc;
}

uint32_t adler32(const uint8_t* data, size_t n) {
    uint32_t a = 1, b = 0;
    for (size_t i = 0; i < n; ++i) {
        a = (a + data[i]) % 65521u;
        b = (b + a) % 65521u;
    }
    return (b << 16) | a;
}

bool zlib_inflate(const uint8_t* src, size_t n, size_t expect, std::vector<uint8_t>& out, std::string& err) {
    out.clear();
    if (n < 6) return (err = "zlib stream too short"), false;
    const uint8_t cmf = src[0], flg = src[1];
    if ((cmf & 0x0F) != 8 || (cmf >> 4) > 7 || ((cmf << 8) | flg) % 31 != 0)
        return (err = "not a zlib deflate stream"), false;
    if (flg & 0x20) return (err = "zlib preset dictionary is not supported"), false;
    out.reserve(expect);
    BitReader br{src + 2, n - 2};
    int last = 0;
    do {
        last = static_cast<int>(br.get(1));
        const uint32_t type = br.get(2);
        if (br.bad) return (err = "deflate: truncated block header"), false;
        if (type == 0) {
            br.align();
            if (br.pos + 4 > br.n) return (err = "deflate: truncated stored block"), false;
            const uint16_t len = rd_le<uint16_t>(br.p + br.pos);
            const uint16_t nlen = rd_le<uint16_t>(br.p + br.pos + 2);
            br.pos += 4;
            if (static_cast<uint16_t>(~nlen) != len) return (err = "deflate: stored block length check failed"), false;
            if (br.pos + len > br.n) return (err = "deflate: truncated stored block"), false;
            if (out.size() + len > expect) return (err = "deflate: output longer than the header says"), false;
            out.insert(out.end(), br.p + br.pos, br.p + br.pos + len);
            br.pos += len;
        } else if (type == 1) {
            if (!fixed_block(br, expect, out, err)) return false;
        } else if (type == 2) {
            if (!dynamic_block(br, expect, out, err)) return false;
        } else {
            return (err = "deflate: reserved block type"), false;
        }
    } while (!last);
    br.align();
    if (out.size() != expect)
        return (err = "deflate: " + std::to_string(out.size()) + " bytes out, the header says " + std::to_string(expect)),
               false;
    if (br.pos + 4 != br.n) return (err = "zlib stream has trailing bytes or lacks its Adler-32"), false;
    const uint8_t* t = br.p + br.pos;
    const uint32_t want = (uint32_t(t[0]) << 24) | (uint32_t(t[1]) << 16) | (uint32_t(t[2]) << 8) | t[3];
    if (adler32(out.data(), out.size()) != want) return (err = "zlib Adler-32 mismatch"), false;
    return true;
}

bool read_cartridge(const std::string& path, const Model& model, Cartridge& out, std::string& err) {
    out = Cartridge{};
    out.path = path;
    std::ifstream f(path, std::ios::binary);
    if (!f) return (err = "cannot read cartridge " + path), false;
    std::vector<uint8_t> blob((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
    if (blob.size() < kHeader) return (err = path + ": shorter than the 128 byte ECPL header"), false;
    const uint8_t* b = blob.data();
    if (std::memcmp(b, "ECPL", 4) != 0) return (err = path + ": not an ECPL file"), false;
    const uint16_t vmaj = rd_le<uint16_t>(b + 4);
    out.version_minor = rd_le<uint16_t>(b + 6);
    out.flags = rd_le<uint32_t>(b + 8);
    const uint32_t count = rd_le<uint32_t>(b + 12);
    out.stored_bytes = rd_le<uint64_t>(b + 16);
    out.raw_bytes = rd_le<uint64_t>(b + 24);
    const uint32_t crc = rd_le<uint32_t>(b + 64);
    out.parity_bytes = rd_le<uint64_t>(b + 72);
    const uint32_t hcrc = rd_le<uint32_t>(b + 112);
    if (vmaj != 1) return (err = path + ": ECPL major version " + std::to_string(vmaj) + " is not supported"), false;
    if (crc32(b, 112) != hcrc) return (err = path + ": ECPL header CRC-32 mismatch"), false;
    if (out.flags & ~3u) return (err = path + ": unknown ECPL flags"), false;
    if (!(out.flags & 2u) && out.parity_bytes != 0) return (err = path + ": parity bytes without the RS flag"), false;
    if (out.stored_bytes > blob.size() || out.parity_bytes > blob.size() ||
        kHeader + out.stored_bytes + out.parity_bytes != blob.size())
        return (err = path + ": ECPL size mismatch"), false;
    if (crc32(b + kHeader, out.stored_bytes) != crc) return (err = path + ": ECPL payload CRC-32 mismatch"), false;
    if (hex(b + 32, 32) != model.fingerprint_hex())
        return (err = path + ": made for another base model (fingerprint " + hex(b + 32, 8) + "..., loaded " +
                      model.fingerprint_hex().substr(0, 16) + "...)"),
               false;
    std::vector<uint8_t> raw;
    if (out.flags & 1u) {
        if (out.raw_bytes > (1ull << 32)) return (err = path + ": raw payload size is implausible"), false;
        if (!zlib_inflate(b + kHeader, out.stored_bytes, out.raw_bytes, raw, err))
            return (err = path + ": " + err), false;
    } else {
        if (out.stored_bytes != out.raw_bytes) return (err = path + ": stored and raw sizes differ"), false;
        raw.assign(b + kHeader, b + kHeader + out.stored_bytes);
    }
    const auto sha = sha256(raw.data(), raw.size());
    if (std::memcmp(sha.data(), b + 80, 32) != 0) return (err = path + ": ECPL raw payload SHA-256 mismatch"), false;

    size_t off = 0;
    auto take = [&](void* dst, size_t k) {
        if (off + k > raw.size()) return false;
        std::memcpy(dst, raw.data() + off, k);
        off += k;
        return true;
    };
    uint32_t pc = 0;
    if (!take(&pc, 4) || pc != count) return (err = path + ": ECPL plate count mismatch"), false;
    for (uint32_t i = 0; i < pc; ++i) {
        uint16_t nl = 0;
        uint8_t S = 0;
        if (!take(&nl, 2)) return (err = path + ": ECPL truncated"), false;
        std::string name(nl, '\0');
        if (!take(name.data(), nl) || !take(&S, 1)) return (err = path + ": ECPL truncated"), false;
        CartridgePlate cp;
        cp.strides.resize(S);
        float scale = 0.f;
        if (!take(cp.strides.data(), 4ull * S) || !take(&cp.half_dim, 4) || !take(&scale, 4))
            return (err = path + ": ECPL truncated"), false;
        const size_t nq = static_cast<size_t>(S) * cp.half_dim;
        if (off + nq > raw.size()) return (err = path + ": ECPL truncated"), false;
        const QLinearDesc* d = model.qlinear(name);
        if (!d || !d->theta) return (err = path + ": plate for unknown module " + name), false;
        if (cp.strides != d->strides || cp.half_dim != d->in / 2)
            return (err = path + ": plate geometry of " + name + " does not match the model"), false;
        if (out.plates.count(name)) return (err = path + ": two plates for " + name), false;
        const int8_t* q = reinterpret_cast<const int8_t*>(raw.data() + off);
        off += nq;
        cp.delta.resize(nq);
        for (size_t k = 0; k < nq; ++k) cp.delta[k] = static_cast<float>(q[k]) * scale;
        out.plates.emplace(std::move(name), std::move(cp));
    }
    uint32_t ml = 0;
    if (!take(&ml, 4) || off + ml != raw.size()) return (err = path + ": ECPL metadata length mismatch"), false;
    json::Value meta;
    if (!json::parse(reinterpret_cast<const char*>(raw.data() + off), ml, meta, err) || !meta.is_object())
        return (err = path + ": ECPL metadata is not a JSON object"), false;
    const json::Value* nm = meta.find("name");
    out.name = nm && nm->is_string() && !nm->str.empty() ? nm->str : stem_of(path);
    return true;
}

bool stack_stages(const float* base, const std::vector<uint32_t>& strides, uint32_t half,
                  const std::vector<const std::vector<float>*>& deltas, std::vector<float>& theta,
                  std::vector<uint32_t>& stage_strides, std::string& err) {
    const size_t S = strides.size();
    theta.clear();
    stage_strides.clear();
    if (deltas.empty()) {
        theta.assign(base, base + S * half);
        stage_strides = strides;
        return true;
    }
    const bool base_active = std::any_of(base, base + S * half, [](float v) { return v != 0.f; });
    for (size_t c = 0; c < deltas.size(); ++c) {
        if (deltas[c]->size() != S * half) return (err = "cartridge delta size does not match the plate"), false;
        if (c > 0 && base_active) {
            for (size_t s = S; s-- > 0;) {
                stage_strides.push_back(strides[s]);
                for (size_t k = 0; k < half; ++k) theta.push_back(-base[s * half + k]);
            }
        }
        const std::vector<float>& dl = *deltas[c];
        for (size_t s = 0; s < S; ++s) {
            stage_strides.push_back(strides[s]);
            for (size_t k = 0; k < half; ++k) theta.push_back(base[s * half + k] + dl[s * half + k]);
        }
    }
    if (stage_strides.size() > kMaxStackStages)
        return (err = std::to_string(stage_strides.size()) + " stacked stages, at most " +
                      std::to_string(kMaxStackStages)),
               false;
    return true;
}

}  // namespace ecq
