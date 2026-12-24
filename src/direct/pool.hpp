// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <vector>
#include <stdexcept>
#include <algorithm>

namespace direct {
constexpr int page_size = 256;
inline void require(bool ok, const char* why) {
    if (!ok) throw std::runtime_error(why);
}

// The page budget is shared. A slot also indexes one fixed recurrent state.
// No allocation or release is permitted while the associated step is in flight.
class Pool {
    struct Slot {
        std::vector<int> pages;
        bool live = false;
    };
    std::vector<Slot> slots;
    std::vector<int> free;
    int limit;
    Slot& lookup(int id) {
        auto& slot = slots.at(id);
        require(slot.live, "inactive request slot");
        return slot;
    }
public:
    Pool(int requests, int tokens) : slots(requests), limit(tokens) {
        require(requests>0 && tokens>0, "empty pool");
        for (int i=(limit-1)/page_size;i>=0;--i) free.push_back(i);
    }
    size_t available() const { return free.size(); }
    int acquire() {
        for (size_t i=0;i<slots.size();++i) if (!slots[i].live) {
            slots[i].live=true;
            return int(i);
        }
        throw std::runtime_error("no free request slot");
    }
    bool has_space(int end) const {
        require(end>0 && end<=limit,"request exceeds context");
        return size_t((end-1)/page_size+1)<=free.size();
    }
    const std::vector<int>& extend(int id, int end) {
        auto& ids=lookup(id).pages;
        require(end>0 && end<=limit, "request exceeds context");
        size_t n=(end+page_size-1)/page_size;
        require(n<=ids.size()+free.size(), "KV page pool exhausted");
        ids.reserve(n);
        while (ids.size()<n) {
            ids.push_back(free.back());
            free.pop_back();
        }
        return ids;
    }
    void release(int id) {
        auto& slot=lookup(id);
        free.insert(free.end(),slot.pages.rbegin(),slot.pages.rend());
        slot.pages.clear();
        slot.live=false;
    }
};
}
