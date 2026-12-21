// Butterfly phase cartridges (.ecpl, spec/FORMAT_SPEC.md section 8): reading and verifying one file, and building
// the rotation stage list of a module from a stack of cartridges (Shotgun) without touching the base weights.
#pragma once

#include <cstddef>
#include <cstdint>
#include <map>
#include <string>
#include <vector>

#include "ecqf.h"

namespace ecq {

// Most Butterfly stages one module runs after stacking (the Metal runner's kMaxRotStages).
constexpr uint32_t kMaxStackStages = 16;

struct CartridgePlate {
    std::vector<uint32_t> strides;  // equal to the module's phase_strides
    uint32_t half_dim = 0;          // in / 2
    std::vector<float> delta;       // [S, half_dim] angle changes: int8 times scale
};

struct Cartridge {
    std::string path;
    std::string name;  // meta "name" when present, else the file stem
    uint16_t version_minor = 0;
    uint32_t flags = 0;
    uint64_t stored_bytes = 0, raw_bytes = 0, parity_bytes = 0;
    std::map<std::string, CartridgePlate> plates;
};

// IEEE CRC-32 (zlib's crc32), and zlib's Adler-32.
uint32_t crc32(const uint8_t* data, size_t n, uint32_t crc = 0);
uint32_t adler32(const uint8_t* data, size_t n);

// Decodes a zlib stream (RFC 1950 header and Adler-32 trailer around RFC 1951 deflate). expect is the exact output
// size; any other size, a preset dictionary, a bad code or a checksum mismatch is an error.
bool zlib_inflate(const uint8_t* src, size_t n, size_t expect, std::vector<uint8_t>& out, std::string& err);

// Reads and verifies one .ecpl against the loaded model: header CRC-32, sizes, payload CRC-32, inflate, raw SHA-256,
// plate count, the base fingerprint, and per plate that the module exists, has a plate, and has the same strides
// and in / 2. Reed-Solomon parity (flag bit 1) is size checked only, not decoded: the CRC and SHA-256 already refuse
// a damaged payload, and repair is left to python/ecqformat.py.
bool read_cartridge(const std::string& path, const Model& model, Cartridge& out, std::string& err);

// The stage list of one module for a cartridge stack applied in order, R_n(...R_2(R_1(x))). Cartridge c contributes
// the module's own stages with theta = base + delta_c; between two cartridges, when the base angles are nonzero, the
// base stages are undone (reversed stage order, negated angles) so every cartridge acts as the rotation it was trained
// as. deltas lists only the cartridges that carry this module, in order; an empty list means the base plate alone.
// base is [S, half] (S = strides.size()). Fails when the result exceeds kMaxStackStages.
bool stack_stages(const float* base, const std::vector<uint32_t>& strides, uint32_t half,
                  const std::vector<const std::vector<float>*>& deltas, std::vector<float>& theta,
                  std::vector<uint32_t>& stage_strides, std::string& err);

}  // namespace ecq
