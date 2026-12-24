// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "tiles.hpp"

namespace direct {
struct OnPeer {
    OnPeer() { check(hipSetDevice(1)); }
    ~OnPeer() { (void)hipSetDevice(0); }
    OnPeer(const OnPeer&)=delete;
};

struct Fence {
    hipEvent_t e{};
    Fence() {check(hipEventCreateWithFlags(&e,hipEventDisableTiming));}
    ~Fence() {(void)hipEventDestroy(e);}
    Fence(const Fence&)=delete;
    void record(hipStream_t s) {check(hipEventRecord(e,s));}
    void wait(hipStream_t s) {check(hipStreamWaitEvent(s,e,0));}
};

// Both projections retain the complete K axis. Each rank owns half the N
// rows of every routed bank. The rank-1 stream owns both peer copies. The
// primary cannot rewind the shared packet before it has waited on done.
struct Peer {
    struct Worker {
        Stream stream;
        Fence done;
        Arena weights{size_t(16)<<30};
        Arena staging{size_t(160)<<20};
        Allocation packet;
        Matrix lm;
        B* output;
        explicit Worker(size_t rows) {
            packet.allocate(rows*2304+8192);
            output=weights.take<B>(std::max(rows*1024,size_t(4)*124160));
        }
        ~Worker() {(void)hipStreamSynchronize(stream.s);}
    };
    Fence ready;
    std::unique_ptr<Worker> worker;
    size_t capacity;
    int64_t calls=0,bytes=0;
    explicit Peer(size_t rows):capacity(rows*2304+8192) {
        int count=0;
        check(hipGetDeviceCount(&count));
        require(count>=2,"TP2 needs two visible gfx1201 devices");
        hipDeviceProp_t prop{};
        check(hipGetDeviceProperties(&prop,1));
        require(std::string_view(prop.gcnArchName).substr(0,7)=="gfx1201","TP2 peer must be gfx1201");
        for(int rank=0;rank<2;rank++) {
            int supported=0;
            check(hipDeviceCanAccessPeer(&supported,rank,1-rank));
            require(supported,"TP2 requires bidirectional HIP peer access");
        }
        OnPeer device;
        worker=std::make_unique<Worker>(rows);
    }
    ~Peer() {
        if(worker) {
            (void)hipSetDevice(1);
            worker.reset();
            (void)hipSetDevice(0);
        }
    }
};
}
