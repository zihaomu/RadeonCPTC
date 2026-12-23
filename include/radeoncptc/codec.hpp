// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace rcptc {
struct Tensor {
    uint32_t n, k, bits;
    std::vector<float> rows, groups;
    std::vector<uint8_t> codes;  // row-major, least significant bits first

    void validate() const;
    std::vector<int8_t> levels() const;
    std::vector<float> decode() const;
    // Native HIP layout for CPTC4. Copy these words to a 16-byte aligned allocation.
    std::vector<uint32_t> device_words() const;
    std::vector<float> device_scales() const;
    void save(const std::string& path) const;
    static Tensor load(const std::string& path);
};

// A column stream has 128 samples. Bit zero of state is the newest symbol's LSB.
int8_t level(uint16_t state);
void validate_book(const uint8_t* table, const uint8_t* marker);
std::vector<uint8_t> encode_column(const float* normalized, unsigned bits);
Tensor quantize(const float* weights, uint32_t n, uint32_t k, unsigned bits = 4);
}  // namespace rcptc
