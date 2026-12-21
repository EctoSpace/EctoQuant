// .ecqf base model reader (spec/FORMAT_SPEC.md sections 2 to 6). Every size comes from the file: layer counts and
// widths from manifest["text_config"], tensor geometry from manifest["tensors"], module geometry from
// manifest["modules"]. Nothing is specific to one model, so the same reader serves the 9B and the 27B.
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <map>
#include <memory>
#include <string>
#include <vector>

#include "json.h"

namespace ecq {

// Read-only whole-file mapping (MapViewOfFile on Windows, mmap elsewhere).
class MappedFile {
public:
    MappedFile() = default;
    ~MappedFile();
    MappedFile(const MappedFile&) = delete;
    MappedFile& operator=(const MappedFile&) = delete;

    bool open(const std::string& path, std::string& err);
    const uint8_t* data() const { return data_; }
    uint64_t size() const { return size_; }

private:
    const uint8_t* data_ = nullptr;
    uint64_t size_ = 0;
#ifdef _WIN32
    void* file_ = nullptr;
    void* mapping_ = nullptr;
#else
    int fd_ = -1;
#endif
};

enum class DType { U32, I32, F16, BF16, F32, I8, U8 };

const char* dtype_name(DType d);
size_t dtype_size(DType d);

struct TensorInfo {
    std::string name;
    DType dtype = DType::U8;
    std::vector<uint64_t> shape;
    uint64_t offset = 0;
    uint64_t nbytes = 0;
};

// One manifest["modules"] entry of type "qlinear", resolved against the tensor table.
struct QLinearDesc {
    std::string name;
    uint32_t out = 0;
    uint32_t in = 0;
    uint32_t bits = 0;         // 3 or 4
    uint32_t group_size = 0;
    uint32_t block_size = 0;   // Hadamard block B
    uint32_t seed = 0;         // rademacher_seed
    int64_t layer = -1;        // -1 when the manifest has null (lm_head)
    std::vector<uint32_t> strides;  // phase_strides, coarse to fine
    const TensorInfo* qweight = nullptr;
    const TensorInfo* scales = nullptr;
    const TensorInfo* zeros = nullptr;
    const TensorInfo* theta = nullptr;   // nullptr when phase_theta is null
    const TensorInfo* signs = nullptr;   // rademacher.{in}.{seed}
    uint32_t words_per_row() const { return bits == 4 ? in / 8 : 3 * in / 32; }
};

struct ModelGeometry {
    uint64_t num_layers = 0;
    uint64_t hidden = 0;
    uint64_t intermediate = 0;
    uint64_t heads = 0;
    uint64_t kv_heads = 0;
    uint64_t head_dim = 0;
    uint64_t vocab = 0;
    std::map<std::string, uint64_t> layer_types;  // layer_type name to count, empty when text_config has none
};

struct EcqfHeader {
    uint16_t version_major = 0;
    uint16_t version_minor = 0;
    uint32_t alignment = 0;
    uint32_t flags = 0;
    uint64_t tensor_count = 0;
    uint64_t data_offset = 0;
    uint64_t data_end = 0;
    uint64_t manifest_offset = 0;
    uint64_t manifest_nbytes = 0;
    uint64_t file_size = 0;
    std::array<uint8_t, 32> table_sha256{};
    std::array<uint8_t, 32> manifest_sha256{};
};

class Model {
public:
    // Maps the file, checks the header and both digests (manifest bytes and the canonical tensor table, spec 3.1),
    // validates every tensor entry, and resolves every qlinear module. Any failure returns false with err set.
    bool open(const std::string& path, std::string& err);

    const EcqfHeader& header() const { return header_; }
    const ModelGeometry& geometry() const { return geometry_; }
    const json::Value& manifest() const { return manifest_; }
    const std::map<std::string, TensorInfo>& tensors() const { return tensors_; }
    const std::vector<QLinearDesc>& qlinears() const { return qlinears_; }
    std::map<std::string, uint64_t> module_type_counts() const { return module_types_; }

    const TensorInfo* tensor(const std::string& name) const;
    const QLinearDesc* qlinear(const std::string& name) const;
    const uint8_t* bytes(const TensorInfo& t) const { return file_.data() + t.offset; }
    std::string fingerprint_hex() const;

private:
    bool parse_header(std::string& err);
    bool parse_tensors(std::string& err);
    bool parse_geometry(std::string& err);
    bool parse_modules(std::string& err);

    MappedFile file_;
    EcqfHeader header_;
    json::Value manifest_;
    ModelGeometry geometry_;
    std::map<std::string, TensorInfo> tensors_;
    std::vector<QLinearDesc> qlinears_;
    std::map<std::string, size_t> qlinear_index_;
    std::map<std::string, uint64_t> module_types_;
};

}  // namespace ecq
