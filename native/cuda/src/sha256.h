// SHA-256 (FIPS 180-4), used to verify the .ecqf header's manifest digest.
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <string>

namespace ecq {

std::array<uint8_t, 32> sha256(const uint8_t* data, size_t n);
std::string hex(const uint8_t* bytes, size_t n);

}  // namespace ecq
