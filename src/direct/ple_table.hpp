// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "runtime.hpp"
#include <sys/mman.h>
#include <unistd.h>
#include <cerrno>

namespace direct {
// The table is a read-only subrange of the RAD mapping. Do not advise
// unrelated weight planes, and never silently downgrade a requested pin.
class PleTable {
    void* locked=nullptr;
    size_t bytes=0;
public:
    PleTable()=default;
    PleTable(const PleTable&)=delete;
    ~PleTable() {if(locked) (void)munlock(locked,bytes);}
    void prepare(const U* data) {
        auto mode=option("RCPTC_PLE");
        if(mode.empty() || mode=="lazy") return;
        long page=sysconf(_SC_PAGESIZE);
        require(page>0,"invalid host page size");
        size_t offset=reinterpret_cast<uintptr_t>(data)%size_t(page);
        auto first=const_cast<U*>(data)-offset;
        bytes=160003584ull*128+offset;
        if(mode=="resident") {
            if(mlock(first,bytes)!=0)
                throw std::runtime_error(std::string("PLE mlock: ")+std::strerror(errno));
            locked=first;
        } else if(mode=="prefetch") {
            // A single WILLNEED may stop after the filesystem's readahead
            // window. Give the kernel a series of bounded asynchronous hints.
            constexpr size_t stride=2<<20;
            for(size_t i=0;i<bytes;i+=stride)
                if(madvise(first+i,std::min(stride,bytes-i),MADV_WILLNEED))
                    throw std::runtime_error(std::string("PLE madvise: ")+std::strerror(errno));
        } else require(false,"RCPTC_PLE expects lazy, prefetch or resident");
    }
};
}
