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
    std::vector<unsigned> refs;
    int limit;
    Slot& lookup(int id) {
        auto& slot = slots.at(id);
        require(slot.live, "inactive request slot");
        return slot;
    }
public:
    Pool(int requests, int tokens) : slots(requests), limit(tokens) {
        require(requests>0 && tokens>0, "empty pool");
        refs.resize((limit-1)/page_size+1);
        for (int i=(limit-1)/page_size;i>=0;--i) free.push_back(i);
    }
    size_t available() const { return free.size(); }
    const std::vector<int>& pages(int slot) { return lookup(slot).pages; }
    // Only full sealed pages are shared. Each branch owns its writable tail.
    void share(int id,int source,size_t count) {
        auto& dst=lookup(id).pages;
        const auto& src=lookup(source).pages;
        require(id!=source && dst.empty() && count<=src.size(),"invalid shared prefix");
        dst.assign(src.begin(),src.begin()+count);
        for(int p:dst) ++refs[p];
    }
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
            ++refs[free.back()];
            free.pop_back();
        }
        return ids;
    }
    void release(int id) {
        auto& slot=lookup(id);
        for(auto it=slot.pages.rbegin();it!=slot.pages.rend();++it)
            if(!--refs[*it]) free.push_back(*it);
        slot.pages.clear();
        slot.live=false;
    }
};
}
