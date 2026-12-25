// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "tiles.hpp"
#include "graph.hpp"
#include "screen.hpp"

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

// Both projections retain the complete K axis. Each rank owns half the
// output channels or half the experts. Rank 1 owns both peer copies. The
// primary cannot rewind the shared packet before it has waited on done.
// Execute both copies on the worker stream inside the captured graph.
// Packet bases are arena-aligned. A trailing candidate can be only 8 bytes.
__global__ void copy_packet(uint2* dst,const uint2* src,size_t bytes) {
    size_t i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i<bytes/8) dst[i]=src[i];
    if(i<bytes%8) reinterpret_cast<U*>(dst)[bytes/8*8+i]=reinterpret_cast<const U*>(src)[bytes/8*8+i];
}
inline void capture_copy(hipStream_t s,void* dst,const void* src,size_t bytes) {
    if(bytes) copy_packet<<<(bytes+2047)/2048,256,0,s>>>(static_cast<uint2*>(dst),static_cast<const uint2*>(src),bytes);
}

// Alternate 32-word strips between the contiguous halves. The same
// permutation maps from token ID to physical row and back. Never split
// one wave's group of candidate IDs across strips.
__host__ __device__ constexpr int vocab_address(int id,int half=124160) {
    int j=id>=half?id-half:id;
    if(!(j&32)) return id;
    return id>=half?j:j+half;
}
__global__ void stripe_vocabulary(B* matrix,int half) {
    int j=(blockIdx.x/32)*64+32+blockIdx.x%32;
    if(j>=half) return;
    auto a=reinterpret_cast<Vec*>(matrix)+size_t(j)*256+threadIdx.x;
    auto b=a+size_t(half)*256;
    Vec temp=*a;
    *a=*b;
    *b=temp;
}
inline void swap_strips(B* data,int half) {
    require(half>0 && half%32==0,"bad vocabulary strip size");
    stripe_vocabulary<<<((half+63)/64)*32,256>>>(data,half);
    check(hipGetLastError());
    check(hipStreamSynchronize(nullptr));
}

__host__ __device__ inline int stripe_expert(int e) {return (e&1)*128+(e>>1);}

// One character per transformer block in execution order. Both layouts
// own the same number of slots. Pick at model load, never mid-session.
inline std::string ownership_map(std::string layout,bool all) {
    if(layout.empty()) return std::string(40,all?'1':'0');
    require(!all && layout.size()==40 && layout.find_first_not_of("01")==std::string::npos,
            "RCPTC_EXPERT_MAP expects 40 bits and no global striping");
    return layout;
}

struct Peer {
    bool push_inputs=enabled("RCPTC_ROUTE_PUSH");
    std::string layout=ownership_map(option("RCPTC_EXPERT_MAP"),enabled("RCPTC_EXPERT_STRIPE"));
    Allocation balance;
    bool striped=enabled("RCPTC_VOCAB_STRIPE");
    bool graph_copies=enabled("RCPTC_GRAPH_COPY");
    bool packed_down=enabled("RCPTC_TP_PACKED");
    bool fuse=enabled("RCPTC_MOE_FUSE");
    bool owned=enabled("RCPTC_TP_EXPERTS");
    bool vector8=enabled("RCPTC_MOE_VECTOR8");
    bool down8=vector8 || enabled("RCPTC_MOE_DOWN8");
    bool pair8=enabled("RCPTC_GATE_PAIR8");
    bool panel_down=enabled("RCPTC_EXPERT_PANEL_DOWN8");
    bool panel=panel_down || enabled("RCPTC_EXPERT_PANEL8");
    bool reuse8=enabled("RCPTC_EXPERT_WMMA8");
    bool ple_pipeline=enabled("RCPTC_PLE_PIPELINE");
    int local_span=0;
    bool late_join=enabled("RCPTC_LATE_JOIN");
    bool local_first=enabled("RCPTC_LOCAL_FIRST");
    bool route_fuse=enabled("RCPTC_ROUTE_FUSE");
    bool expert_tile=enabled("RCPTC_EXPERT_TILE");
    bool down_send=enabled("RCPTC_DOWN_SEND");
    bool sparse=enabled("RCPTC_TP_SPARSE_REPLY");
    bool wide=enabled("RCPTC_WIDE_VERIFY");
    bool verify_tiles=enabled("RCPTC_TP_WMMA");
    struct Worker {
        Stream stream;
        Fence done;
        Arena weights{size_t(16)<<30};
        Arena staging{size_t(160)<<20};
        Allocation packet;
        std::unique_ptr<Arena> quant;
        Matrix lm;
        std::unique_ptr<ExactScreen> screen;
        B* output;
        unsigned long long* returned_rows=nullptr;
        Worker(size_t rows,bool wide,bool owned) {
            packet.allocate(rows*2304+8192);
            output=weights.take<B>(std::max(rows*(owned?2048:1024),size_t(wide?8:4)*124160));
        }
        ~Worker() {(void)hipStreamSynchronize(stream.s);}
    };
    Fence ready;
    std::unique_ptr<Worker> worker;
    size_t capacity;
    int64_t calls=0,bytes=0;
    Graph::Builder* recording=nullptr;
    // A single packet is live at a time. Issue the worker first so the
    // primary can run its local shard and shared branch before the join.
    template<class F> void issue(hipStream_t s,Dispatch packet,F project,const DeviceGraph* local=nullptr) {
        if(recording) {
            packet.captured=graph_copies;
            recording->issue(packet,[&](DeviceGraph& remote) {
                OnPeer guard;
                Capture capture;
                capture.begin(worker->stream.s);
                if(packet.captured && !packet.published) capture_copy(worker->stream.s,worker->packet.ptr,packet.request,packet.send_bytes);
                project(worker->stream.s);
                if(packet.captured) capture_copy(worker->stream.s,packet.destination,packet.reply,packet.receive_bytes);
                check(hipGetLastError());
                capture.finish(remote);
            });
            return;
        }
        // The ready event covers the packet producer only. Queue independent
        // primary work before changing devices when replaying a captured pair.
        ready.record(s);
        if(local) local->launch(s);
        OnPeer guard;
        auto remote=worker->stream.s;
        ready.wait(remote);
        if(!packet.captured && !packet.published) check(hipMemcpyPeerAsync(worker->packet.ptr,1,packet.request,0,packet.send_bytes,remote));
        project(remote);
        if(!packet.captured && packet.receive_bytes) check(hipMemcpyPeerAsync(packet.destination,0,packet.reply,1,packet.receive_bytes,remote));
        worker->done.record(remote);
        ++calls;
        bytes+=packet.send_bytes+packet.receive_bytes;
    }
    void join(hipStream_t s) {
        if(recording) recording->join();
        else worker->done.wait(s);
    }
    // Capacity queries are outside graph execution. Do not move this
    // readback into issue() or add a host decision between experts.
    uint64_t transferred() const {
        if(!sparse) return bytes;
        OnPeer device;
        unsigned long long rows=0;
        check(hipMemcpyAsync(&rows,worker->returned_rows,sizeof(rows),hipMemcpyDeviceToHost,worker->stream.s));
        worker->stream.wait();
        return bytes+rows*2048*sizeof(B);
    }
    explicit Peer(size_t rows):capacity(rows*2304+8192) {
        auto span=option("RCPTC_LOCAL_SPAN");
        require(span.empty() || span=="0" || span=="1" || span=="2","RCPTC_LOCAL_SPAN expects 0, 1 or 2");
        if(!span.empty()) local_span=span[0]-'0';
        require(!local_span || owned,"local spans require expert ownership");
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
        require(!panel_down || !enabled("RCPTC_EXPERT_PANEL8"),"select one eight-row panel layout");
        require(!panel || owned,"eight-row panels require TP2 ownership");
        require(owned || (!push_inputs && layout.find('1')==std::string::npos),"expert striping and publication require TP2 ownership");
        if(push_inputs) {
            auto status=hipDeviceEnablePeerAccess(1,0);
            if(status==hipErrorPeerAccessAlreadyEnabled) (void)hipGetLastError();
            else check(status);
        }
        if(enabled("RCPTC_TRACE_BALANCE")) {
            require(owned,"balance tracing requires owned experts");
            balance.allocate(3*sizeof(unsigned long long));
            check(hipMemset(balance.ptr,0,3*sizeof(unsigned long long)));
        }
        OnPeer device;
        require(!expert_tile || (owned && fuse),"expert tiles require fused expert ownership");
        require(!down_send || sparse,"direct Down send requires RCPTC_TP_SPARSE_REPLY");
        require(!sparse || owned,"sparse reply requires RCPTC_TP_EXPERTS");
        if(graph_copies || sparse) {
            auto status=hipDeviceEnablePeerAccess(0,0);
            if(status==hipErrorPeerAccessAlreadyEnabled) (void)hipGetLastError();
            else check(status);
        }
        require(!owned || (!packed_down && !verify_tiles),"expert ownership requires cached banks and its own tile policy");
        worker=std::make_unique<Worker>(rows,wide,owned);
        if(sparse) {
            worker->returned_rows=worker->weights.take<unsigned long long>(1);
            check(hipMemsetAsync(worker->returned_rows,0,sizeof(unsigned long long),worker->stream.s));
            worker->stream.wait();
        }
    }
    ~Peer() {
        if(balance.ptr) {
            unsigned long long t[3];
            if(hipMemcpy(t,balance.ptr,sizeof(t),hipMemcpyDeviceToHost)==hipSuccess)
                std::cerr<<"balance_windows="<<t[0]<<" remote_routes="<<t[1]<<" abs_gap="<<t[2]<<'\n';
        }
        if(worker) {
            (void)hipSetDevice(1);
            worker.reset();
            (void)hipSetDevice(0);
        }
    }
};
}
