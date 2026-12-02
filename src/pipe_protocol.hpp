#pragma once

#include <cstdint>
#include <cstring>
#include <vector>

#include "likelihood.hpp"

// Ensure these match latsham_mcmc.ipynb
constexpr uint8_t MSG_REQUEST = 0;
constexpr uint8_t MSG_COMPLETED = 6;
constexpr uint8_t MSG_ABORTED = 7;
constexpr uint8_t TYPE_FLOAT = 0;
constexpr uint8_t TYPE_DOUBLE = 1;

inline void append_little_endian_uint32(std::vector<uint8_t>& bytes, uint32_t value) {
    for (int shift = 0; shift < 32; shift += 8)
        bytes.push_back(static_cast<uint8_t>((value >> shift) & 0xff));
}

inline void append_little_endian_double(std::vector<uint8_t>& bytes, double value) {
    uint64_t bits;
    static_assert(sizeof(bits) == sizeof(value));
    std::memcpy(&bits, &value, sizeof(bits));
    for (int shift = 0; shift < 64; shift += 8)
        bytes.push_back(static_cast<uint8_t>((bits >> shift) & 0xff));
}

inline std::vector<uint8_t> encode_result_message(const LikelihoodResult& result) {
    std::vector<uint8_t> bytes;
    bytes.push_back(result.success ? MSG_COMPLETED : MSG_ABORTED);
    bytes.push_back(TYPE_DOUBLE);
    append_little_endian_uint32(bytes, result.success ? 1 : 0);
    if (result.success)
        append_little_endian_double(bytes, result.lnlike);
    return bytes;
}
