// SPDX-License-Identifier: Apache-2.0
#include "radeoncptc/hip.h"
#include "wave32.cuh"
#include <algorithm>
#include <cstring>
#include <memory>
#include <new>
#include <vector>

namespace rcptc_device {
struct Class {
    const void* const* w;
    const void* const* s;
};
struct Launch {
    const int8_t* x;
    const float* xs;
    uint16_t* y;
    Class c[2];
    const int32_t* off;
    const uint32_t* map;
    unsigned T, n_expert, x_ld, xs_ld, y_ld;
};
#include "cptc4.inl"

template<unsigned Tiles, bool Map>
__global__ __launch_bounds__(256) __attribute__((amdgpu_waves_per_eu(Tiles==8?6:8,Tiles==8?6:8)))
void grouped(Launch g) {
    run<Tiles,8,false,Map>(g);
}
} // namespace rcptc_device

struct rcptc_plan {
    rcptc_device::Launch args{};
    int device{};
    unsigned tiles{}, spans{};
    void* metadata{};
    ~rcptc_plan() { if (metadata) (void)hipFree(metadata); }
};

namespace {
template<class T> bool aligned(const T* p, uintptr_t align) {
    return p && !(reinterpret_cast<uintptr_t>(p) % align);
}
#define RC_TRY(call) do {const auto status=(call); if(status!=hipSuccess) return status;} while(0)
}

extern "C" int rcptc_create(rcptc_plan** out,uint32_t n,uint32_t k,uint32_t experts,
                            const int32_t* offsets,const uint32_t* w,const float* s) try {
    if (!out) return hipErrorInvalidValue;
    *out=nullptr;
    if (n!=2048 || k!=256 || !experts || experts>256 || !offsets || offsets[0]!=0 ||
        !aligned(w,16) || !aligned(s,4)) return hipErrorInvalidValue;
    for (unsigned i=0;i<experts;++i)
        if (offsets[i]>offsets[i+1]) return hipErrorInvalidValue;
    const unsigned rows=offsets[experts];
    if (!rows || rows>1048576) return hipErrorInvalidValue;
    auto plan=std::make_unique<rcptc_plan>();
    RC_TRY(hipGetDevice(&plan->device));
    hipDeviceProp_t props{};
    RC_TRY(hipGetDeviceProperties(&props,plan->device));
    if (props.warpSize!=32 || std::strncmp(props.gcnArchName,"gfx1201",7)!=0)
        return hipErrorNoBinaryForGpu;

    // Each run owns one expert and at most eight WMMA tiles. At small M
    // build no map: blocks find the owner in parallel from the prefix sum.
    auto& g=plan->args;
    g.T=rows; g.n_expert=experts; g.x_ld=k; g.xs_ld=k/128; g.y_ld=n;
    plan->tiles=rows<=32 ? 1 : rows>=32*experts ? 8 : 4;
    std::vector<uint32_t> map{0};
    if (plan->tiles!=1) {
        const unsigned step=16*plan->tiles;
        for (unsigned i=0;i<experts;++i) {
            const unsigned end=offsets[i+1];
            for (unsigned at=offsets[i];at<end;at+=step) {
                unsigned count=std::min(step,end-at);
                map.push_back(i | (plan->tiles==8 ? (count<<16) : 0));
                map.push_back(at);
                ++map[0];
            }
        }
    }
    plan->spans=map[0] ? map[0] : rows;
    // The table contains even and odd experts in two contiguous classes.
    unsigned stride=(experts+1)/2;
    std::vector<const void*> ptr(4*stride);
    for (unsigned i=0;i<experts;++i) {
        unsigned index=(i%2)*stride+i/2;
        ptr[index]=w+size_t(i)*n*k/8;
        ptr[index+2*stride]=s+size_t(i)*(n+k/128);
    }
    const size_t tp=ptr.size()*sizeof(void*), op=(experts+1)*sizeof(int32_t);
    std::vector<uint8_t> tmp(tp+op+map.size()*sizeof(uint32_t));
    std::memcpy(tmp.data(),ptr.data(),tp);
    std::memcpy(tmp.data()+tp,offsets,op);
    std::memcpy(tmp.data()+tp+op,map.data(),map.size()*4);
    RC_TRY(hipMalloc(&plan->metadata,tmp.size()));
    auto data=static_cast<uint8_t*>(plan->metadata);
    auto table=reinterpret_cast<const void* const*>(data);
    for (unsigned i=0;i<2;++i) g.c[i]={table+i*stride,table+(i+2)*stride};
    g.off=reinterpret_cast<const int32_t*>(data+tp);
    g.map=reinterpret_cast<const uint32_t*>(data+tp+op);
    RC_TRY(hipMemcpy(data,tmp.data(),tmp.size(),hipMemcpyHostToDevice));
    *out=plan.release();
    return hipSuccess;
} catch(const std::bad_alloc&) {
    return hipErrorOutOfMemory;
}

extern "C" int rcptc_run(const rcptc_plan* plan,const int8_t* x,const float* xs,uint16_t* y,
                         void* stream) {
    if (!plan || !aligned(x,8) || !aligned(xs,4) || !aligned(y,16)) return hipErrorInvalidValue;
    int device;
    RC_TRY(hipGetDevice(&device));
    if (device!=plan->device) return hipErrorInvalidDevice;
    auto g=plan->args;
    g.x=x; g.xs=xs; g.y=y;
    const auto q=static_cast<hipStream_t>(stream);
    const dim3 grid(16,plan->spans);
    using rcptc_device::grouped;
    if (plan->tiles==1) grouped<1,false><<<grid,256,0,q>>>(g);
    else if (plan->tiles==4) grouped<4,true><<<grid,256,0,q>>>(g);
    else grouped<8,true><<<grid,256,0,q>>>(g);
    return hipGetLastError();
}

extern "C" int rcptc_destroy(rcptc_plan* plan) {
    if (!plan) return hipSuccess;
    int device;
    RC_TRY(hipGetDevice(&device));
    if (device!=plan->device) return hipErrorInvalidDevice;
    const auto status=hipFree(plan->metadata);
    plan->metadata=nullptr;
    delete plan;
    return status;
}
extern "C" const char* rcptc_error(int rc) { return hipGetErrorString(static_cast<hipError_t>(rc)); }
