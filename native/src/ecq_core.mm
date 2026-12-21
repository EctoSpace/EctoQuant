// EctoQuant native core implementation. See ecq_core.h.
#include "ecq_core.h"

#include <dlfcn.h>
#include <fcntl.h>
#include <mach/mach.h>
#include <mach/mach_time.h>
#include <sys/mman.h>
#include <sys/resource.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <stdexcept>

namespace ecq {

static const size_t kAlign = 128;
static const size_t kHeader = 128;

static std::string hex32(const uint8_t* p) {
    static const char* d = "0123456789abcdef";
    std::string s;
    for (int i = 0; i < 32; ++i) {
        s.push_back(d[p[i] >> 4]);
        s.push_back(d[p[i] & 15]);
    }
    return s;
}

static size_t itemsize(const std::string& dt) {
    if (dt == "u32" || dt == "i32" || dt == "f32") return 4;
    if (dt == "f16" || dt == "bf16") return 2;
    if (dt == "i8" || dt == "u8") return 1;
    return 0;
}

Model::~Model() {
    windows_.clear();
    if (base_) munmap(base_, map_len_);
    if (fd_ >= 0) close(fd_);
}

bool Model::open(const std::string& path, id<MTLDevice> dev, std::string& err) {
    fd_ = ::open(path.c_str(), O_RDONLY);
    if (fd_ < 0) { err = "cannot open " + path; return false; }
    struct stat st;
    fstat(fd_, &st);
    file_size = (uint64_t)st.st_size;
    uint8_t hdr[kHeader];
    if (pread(fd_, hdr, kHeader, 0) != (ssize_t)kHeader) { err = "short header"; return false; }

    NSData* mdata = nil;
    if (memcmp(hdr, "HSOS3\0\0\0", 8) == 0) {
        kind = "hsos3";
        uint64_t count, first, size;
        memcpy(&count, hdr + 16, 8);
        memcpy(&first, hdr + 24, 8);
        memcpy(&size, hdr + 32, 8);
        if (size != file_size) { err = "hsos3 size mismatch"; return false; }
        fingerprint_hex = hex32(hdr + 40);
        std::string mp = path.substr(0, path.find_last_of('/') + 1) + "manifest.json";
        mdata = [NSData dataWithContentsOfFile:[NSString stringWithUTF8String:mp.c_str()]];
        if (!mdata) { err = "missing sibling manifest.json"; return false; }
    } else if (memcmp(hdr, "ECQF", 4) == 0) {
        kind = "ecqf";
        uint16_t vmaj;
        uint64_t moff, mlen, size;
        memcpy(&vmaj, hdr + 4, 2);
        memcpy(&moff, hdr + 40, 8);
        memcpy(&mlen, hdr + 48, 8);
        memcpy(&size, hdr + 56, 8);
        if (vmaj != 1) { err = "unsupported ecqf major version"; return false; }
        if (size != file_size || moff + mlen > file_size) { err = "ecqf size mismatch"; return false; }
        fingerprint_hex = hex32(hdr + 64);
        NSMutableData* md = [NSMutableData dataWithLength:mlen];
        if (pread(fd_, md.mutableBytes, mlen, (off_t)moff) != (ssize_t)mlen) { err = "short manifest"; return false; }
        mdata = md;
    } else {
        err = "unknown magic (expected ECQF or HSOS3)";
        return false;
    }
    NSError* jerr = nil;
    manifest_ = [NSJSONSerialization JSONObjectWithData:mdata options:0 error:&jerr];
    if (!manifest_) { err = "manifest JSON parse failed"; return false; }

    NSDictionary* tt = manifest_[@"tensors"];
    uint64_t max_tensor = 0;
    for (NSString* k in tt) {
        NSDictionary* t = tt[k];
        Tensor x;
        x.dtype = [t[@"dtype"] UTF8String];
        for (NSNumber* n in t[@"shape"]) x.shape.push_back(n.longLongValue);
        x.offset = [t[@"offset"] unsignedLongLongValue];
        x.nbytes = [t[@"nbytes"] unsignedLongLongValue];
        uint64_t prod = 1;
        for (auto d : x.shape) prod *= (uint64_t)d;
        if (x.offset % kAlign || x.offset < kHeader || x.offset + x.nbytes > file_size ||
            prod * itemsize(x.dtype) != x.nbytes) {
            err = std::string("invalid tensor entry ") + [k UTF8String];
            return false;
        }
        max_tensor = std::max(max_tensor, x.nbytes);
        tensors_[[k UTF8String]] = x;
    }

    const size_t page = (size_t)getpagesize();
    map_len_ = ((size_t)file_size + page - 1) / page * page;
    void* p = mmap(nullptr, map_len_, PROT_READ, MAP_SHARED, fd_, 0);
    if (p == MAP_FAILED) { err = "mmap failed"; return false; }
    base_ = (uint8_t*)p;

    const uint64_t maxlen = (uint64_t)dev.maxBufferLength / page * page;
    if (map_len_ <= maxlen) {
        window_step_ = map_len_;
        id<MTLBuffer> b = [dev newBufferWithBytesNoCopy:base_ length:map_len_
                                                options:MTLResourceStorageModeShared deallocator:nil];
        if (!b) { err = "newBufferWithBytesNoCopy failed"; return false; }
        windows_.push_back(b);
    } else {
        // Overlapping windows: window k covers [k*S, k*S + L); any tensor fits wholly in window offset/S.
        const uint64_t L = maxlen;
        const uint64_t S = (L - max_tensor) / page * page;
        if (S == 0) { err = "tensor larger than maxBufferLength"; return false; }
        window_step_ = S;
        for (uint64_t start = 0; start < map_len_; start += S) {
            uint64_t len = std::min<uint64_t>(L, map_len_ - start);
            id<MTLBuffer> b = [dev newBufferWithBytesNoCopy:base_ + start length:len
                                                    options:MTLResourceStorageModeShared deallocator:nil];
            if (!b) { err = "newBufferWithBytesNoCopy failed (window)"; return false; }
            windows_.push_back(b);
        }
    }
    return true;
}

const Tensor& Model::tensor(const std::string& name) const {
    auto it = tensors_.find(name);
    if (it == tensors_.end()) throw std::runtime_error("missing tensor " + name);
    return it->second;
}

BufRef Model::bind(const std::string& name) const {
    const Tensor& t = tensor(name);
    size_t k = (size_t)(t.offset / window_step_);
    BufRef r;
    r.buf = windows_[k];
    r.off = (NSUInteger)(t.offset - k * window_step_);
    return r;
}

const uint8_t* Model::host(const std::string& name) const { return base_ + tensor(name).offset; }

uint64_t Model::resident_bytes() const {
    if (!base_) return 0;
    const size_t page = (size_t)getpagesize();
    std::vector<char> vec(map_len_ / page);
    if (mincore(base_, map_len_, vec.data()) != 0) return 0;
    uint64_t n = 0;
    for (char c : vec) n += (c & 1) ? page : 0;
    return n;
}

NSDictionary* Model::module(const std::string& name) const {
    return manifest_[@"modules"][[NSString stringWithUTF8String:name.c_str()]];
}

bool Gpu::init(const std::string& metallib_path, std::string& err) {
    dev = MTLCreateSystemDefaultDevice();
    if (!dev) { err = "no Metal device"; return false; }
    queue = [dev newCommandQueue];
    NSError* e = nil;
    lib = [dev newLibraryWithURL:[NSURL fileURLWithPath:[NSString stringWithUTF8String:metallib_path.c_str()]] error:&e];
    if (!lib) { err = "cannot load metallib " + metallib_path; return false; }
    return true;
}

id<MTLComputePipelineState> Gpu::pipe(const std::string& fn) {
    auto it = pipes_.find(fn);
    if (it != pipes_.end()) return it->second;
    id<MTLFunction> f = [lib newFunctionWithName:[NSString stringWithUTF8String:fn.c_str()]];
    if (!f) throw std::runtime_error("missing kernel " + fn);
    NSError* e = nil;
    id<MTLComputePipelineState> p = [dev newComputePipelineStateWithFunction:f error:&e];
    if (!p) throw std::runtime_error("pipeline failed " + fn);
    pipes_[fn] = p;
    return p;
}

bool resolve_qlinear(const Model& m, Gpu& g, const std::string& name, QLinear& q, std::string& err) {
    NSDictionary* d = m.module(name);
    if (!d || ![d[@"type"] isEqualToString:@"qlinear"]) { err = "not a qlinear: " + name; return false; }
    q.name = name;
    q.out = [d[@"out"] unsignedIntValue];
    q.in = [d[@"in"] unsignedIntValue];
    q.bits = [d[@"bits"] unsignedIntValue];
    q.group = [d[@"group_size"] unsignedIntValue];
    q.block = [d[@"block_size"] unsignedIntValue];
    q.seed = [d[@"rademacher_seed"] unsignedIntValue];
    if ((q.bits != 3 && q.bits != 4) || q.group != 128 || q.block > 2048 || q.in % q.block || q.in % 32) {
        err = "unsupported qlinear geometry: " + name;
        return false;
    }
    q.qweight = m.bind([d[@"qweight"] UTF8String]);
    q.scales = m.bind([d[@"scales"] UTF8String]);
    q.zeros = m.bind([d[@"zeros"] UTF8String]);
    q.signs = m.bind("rademacher." + std::to_string(q.in) + "." + std::to_string(q.seed));
    q.strides.clear();
    for (NSNumber* s in d[@"phase_strides"]) q.strides.push_back(s.unsignedIntValue);
    id th = d[@"phase_theta"];
    q.has_plate = th && th != [NSNull null];
    q.plate_active = false;
    if (q.has_plate) {
        std::string tn = [th UTF8String];
        q.theta = m.bind(tn);
        const Tensor& t = m.tensor(tn);
        const float* v = (const float*)m.host(tn);
        for (uint64_t i = 0; i < t.nbytes / 4; ++i) {
            if (v[i] != 0.0f) { q.plate_active = true; break; }
        }
        if (q.strides.size() > kMaxRotStages) { err = "too many plate stages: " + name; return false; }
    }
    q.base_active = q.plate_active;
    (void)g;
    return true;
}

void QScratch::ensure(id<MTLDevice> dev, size_t tokens, size_t in_dim) {
    size_t need = tokens * in_dim * 4;
    if (!xr || xr.length < need) xr = [dev newBufferWithLength:need options:MTLResourceStorageModeShared];
    size_t needs = tokens * (in_dim / 128) * 4;
    if (!xsum || xsum.length < needs) xsum = [dev newBufferWithLength:needs options:MTLResourceStorageModeShared];
}

struct RotParams {
    uint32_t in_dim, block, n_stages, group_size;
    uint32_t strides[kMaxRotStages];
    float inv_sqrt_block;
};

struct QmmParams {
    uint32_t out_dim, in_dim, words_per_row, groups_per_row, accumulate, n_tokens;
};

void encode_qlinear(Gpu& g, id<MTLComputeCommandEncoder> enc, const QLinear& q, QScratch& s,
                    id<MTLBuffer> x, NSUInteger x_off, id<MTLBuffer> y, NSUInteger y_off,
                    uint32_t n_tokens, bool accumulate, bool fast_prefill, bool verify_rows) {
    RotParams rp{};
    rp.in_dim = q.in;
    rp.block = q.block;
    rp.group_size = q.group;
    rp.inv_sqrt_block = 1.0f / std::sqrt((float)q.block);
    const std::vector<uint32_t>& st = (q.theta_override && !q.override_strides.empty()) ? q.override_strides : q.strides;
    rp.n_stages = q.plate_active ? (uint32_t)std::min(st.size(), kMaxRotStages) : 0;
    for (size_t i = 0; i < st.size() && i < kMaxRotStages; ++i) rp.strides[i] = st[i];

    [enc setComputePipelineState:g.pipe("ecq_rotate")];
    [enc setBuffer:x offset:x_off atIndex:0];
    [enc setBuffer:q.signs.buf offset:q.signs.off atIndex:1];
    if (q.theta_override) {
        [enc setBuffer:q.theta_override offset:0 atIndex:2];
    } else if (q.has_plate) {
        [enc setBuffer:q.theta.buf offset:q.theta.off atIndex:2];
    } else {
        [enc setBuffer:q.signs.buf offset:q.signs.off atIndex:2];  // unused when n_stages == 0
    }
    [enc setBuffer:s.xr offset:0 atIndex:3];
    [enc setBuffer:s.xsum offset:0 atIndex:4];
    [enc setBytes:&rp length:sizeof(rp) atIndex:5];
    [enc dispatchThreadgroups:MTLSizeMake(q.in / q.block, n_tokens, 1)
        threadsPerThreadgroup:MTLSizeMake(std::min<uint32_t>(q.block / 2, 1024), 1, 1)];

    QmmParams mp{};
    mp.out_dim = q.out;
    mp.in_dim = q.in;
    mp.words_per_row = q.bits == 4 ? q.in / 8 : 3 * q.in / 32;
    mp.groups_per_row = q.in / q.group;
    mp.accumulate = accumulate ? 1 : 0;
    mp.n_tokens = n_tokens;
    const bool tiled = n_tokens > 1;
    static const uint32_t qmv_rows = [] {
        const char* e = getenv("ECQ_QMV_ROWS");
        uint32_t r = e ? (uint32_t)atoi(e) : 2;
        return (r == 2 || r == 4) ? r : 1u;
    }();
    if (verify_rows) {
        if (n_tokens < 1 || n_tokens > 4) throw std::runtime_error("verify_rows supports 1 to 4 tokens");
        if (qmv_rows == 1) throw std::runtime_error("speculative verify needs the multi-row decode matvec (ECQ_QMV_ROWS 2 or 4)");
        // Rows per simdgroup only decide how many rows share one load of the input chunk; the arithmetic of each
        // row is the same for R = 2, 4 or 8, so any R matches the R = 2 or 4 decode kernel bit for bit.
        // Measured best on an M4 Pro (median of 9, 2 rows): 3-bit 2 rows per simdgroup, 4-bit 4.
        auto rows_env = [](const char* name, uint32_t dflt) {
            const char* e = getenv(name);
            uint32_t r = e ? (uint32_t)atoi(e) : dflt;
            return (r == 2 || r == 4 || r == 8) ? r : dflt;
        };
        static const uint32_t verify_rows3 = rows_env("ECQ_VERIFY_ROWS3", 2), verify_rows4 = rows_env("ECQ_VERIFY_ROWS4", 4);
        const uint32_t verify_rows_per_sg = q.bits == 4 ? verify_rows4 : verify_rows3;
        const std::string f = std::string(q.bits == 4 ? "ecq_qmv4r" : "ecq_qmv3r") + std::to_string(verify_rows_per_sg) + "t" + std::to_string(n_tokens);
        [enc setComputePipelineState:g.pipe(f)];
        [enc setBuffer:q.qweight.buf offset:q.qweight.off atIndex:0];
        [enc setBuffer:q.scales.buf offset:q.scales.off atIndex:1];
        [enc setBuffer:q.zeros.buf offset:q.zeros.off atIndex:2];
        [enc setBuffer:s.xr offset:0 atIndex:3];
        [enc setBuffer:s.xsum offset:0 atIndex:4];
        [enc setBuffer:y offset:y_off atIndex:5];
        [enc setBytes:&mp length:sizeof(mp) atIndex:6];
        const uint32_t rows_per_tg = 8 * verify_rows_per_sg;
        [enc dispatchThreadgroups:MTLSizeMake((q.out + rows_per_tg - 1) / rows_per_tg, 1, 1) threadsPerThreadgroup:MTLSizeMake(32 * 8, 1, 1)];
        return;
    }
    std::string fn = q.bits == 4 ? (tiled ? "ecq_qmm4" : "ecq_qmv4") : (tiled ? "ecq_qmm3" : "ecq_qmv3");
    uint32_t rows_per_sg = 1;
    if (!tiled && qmv_rows > 1) {
        fn += "r" + std::to_string(qmv_rows);
        rows_per_sg = qmv_rows;
    }
    [enc setComputePipelineState:g.pipe(fn)];
    [enc setBuffer:q.qweight.buf offset:q.qweight.off atIndex:0];
    [enc setBuffer:q.scales.buf offset:q.scales.off atIndex:1];
    [enc setBuffer:q.zeros.buf offset:q.zeros.off atIndex:2];
    [enc setBuffer:s.xr offset:0 atIndex:3];
    [enc setBuffer:s.xsum offset:0 atIndex:4];
    [enc setBuffer:y offset:y_off atIndex:5];
    [enc setBytes:&mp length:sizeof(mp) atIndex:6];
    if (fast_prefill && tiled && q.out % 64 == 0 && q.in % 64 == 0 && q.group == 128) {
        // Smallest token tile (32, 48 or 64) that covers the chunk; longer chunks use 64-token tiles.
        const uint32_t fn = n_tokens <= 32 ? 32 : n_tokens <= 48 ? 48 : 64;
        const std::string f = std::string(q.bits == 4 ? "ecq_qgemm4_f" : "ecq_qgemm3_f") + std::to_string(fn);
        // Split K when the output tiles alone cannot fill the GPU (narrow outputs such as 5120-row down_proj).
        const uint32_t tiles = (q.out / 64) * ((n_tokens + fn - 1) / fn), steps = q.in / 64;
        constexpr uint32_t target = 256;  // threadgroups to aim for (measured best of 160 / 256 / 400 on M4 Pro)
        uint32_t nsplit = std::min<uint32_t>({(target + tiles - 1) / tiles, 8u, std::max<uint32_t>(steps / 8, 1u)});
        if (nsplit < 2) nsplit = 1;
        [enc setComputePipelineState:g.pipe(f)];
        [enc setBytes:&nsplit length:4 atIndex:7];
        if (nsplit > 1) {
            const size_t need = (size_t)nsplit * n_tokens * q.out * 4;
            if (!s.part || s.part.length < need) s.part = [g.dev newBufferWithLength:need options:MTLResourceStorageModePrivate];
            [enc setBuffer:s.part offset:0 atIndex:5];
        }
        [enc dispatchThreadgroups:MTLSizeMake(q.out / 64, (n_tokens + fn - 1) / fn, nsplit)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        if (nsplit > 1) {
            const uint32_t rp[3] = {n_tokens * q.out, nsplit, accumulate ? 1u : 0u};
            [enc setComputePipelineState:g.pipe("ecq_splitk_reduce")];
            [enc setBuffer:s.part offset:0 atIndex:0];
            [enc setBuffer:y offset:y_off atIndex:1];
            [enc setBytes:rp length:sizeof rp atIndex:2];
            [enc dispatchThreads:MTLSizeMake(rp[0], 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }
        return;
    }
    const bool gemm = tiled && q.out % 32 == 0 && !getenv("ECQ_NO_GEMM");
    if (gemm) {
        [enc setComputePipelineState:g.pipe(q.bits == 4 ? "ecq_qgemm4" : "ecq_qgemm3")];
        [enc dispatchThreadgroups:MTLSizeMake(q.out / 32, (n_tokens + 31) / 32, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        return;
    }
    const uint32_t rows_per_tg = 8 * rows_per_sg, tile = 8;
    [enc dispatchThreadgroups:MTLSizeMake((q.out + rows_per_tg - 1) / rows_per_tg, tiled ? (n_tokens + tile - 1) / tile : 1, 1)
        threadsPerThreadgroup:MTLSizeMake(32 * 8, 1, 1)];
}

std::string default_metallib_path() {
    Dl_info info;
    if (dladdr((const void*)&default_metallib_path, &info) && info.dli_fname) {
        std::string p = info.dli_fname;
        return p.substr(0, p.find_last_of('/') + 1) + "ectoquant.metallib";
    }
    return "ectoquant.metallib";
}

double now_seconds() {
    static mach_timebase_info_data_t tb;
    if (tb.denom == 0) mach_timebase_info(&tb);
    return (double)mach_absolute_time() * tb.numer / tb.denom * 1e-9;
}

size_t peak_rss_bytes() {
    struct rusage ru;
    getrusage(RUSAGE_SELF, &ru);
    return (size_t)ru.ru_maxrss;  // bytes on macOS
}

}  // namespace ecq
