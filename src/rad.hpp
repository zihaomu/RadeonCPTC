// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "radeoncptc/codec.hpp"
#include <cstddef>
#include <unordered_map>

namespace rcptc {
// Views remain valid only while their read-only mapping is alive.
struct Plane {
    const unsigned char* data;
    size_t bytes;
    uint32_t type;
};
struct Record {
    std::string scheme, transform;
    std::vector<uint64_t> shape;
    std::vector<Plane> planes;
};
class Rad {
    const unsigned char* data_;
    size_t bytes_;
    std::unordered_map<std::string,Record> records_;
    void parse();
public:
    explicit Rad(const char* path);
    Rad(const Rad&) = delete;
    Rad& operator=(const Rad&) = delete;
    ~Rad();
    const Record& get(const std::string&) const;
    size_t size() const { return records_.size(); }
    Tensor down(unsigned layer, unsigned expert, unsigned rank=0, unsigned tp=1) const;
};
}
