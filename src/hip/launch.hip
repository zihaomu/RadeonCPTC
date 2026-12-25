// SPDX-License-Identifier: Apache-2.0
#include "radeoncptc/hip.h"
#include "cptc_register.cuh"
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
    const int32_t* sorted;
    unsigned inv_k;
    unsigned T, n_expert, x_ld, xs_ld, y_ld;
};
#include "cptc4.inl"
#include "activation.inl"

template<bool Uniform>
__global__ __launch_bounds__(128) void projected(Launch g) {
    projection<Uniform>(g,blockIdx.y+blockIdx.z*gridDim.y);
}

template<unsigned Tiles, bool Map>
__global__ __launch_bounds__(256) __attribute__((amdgpu_waves_per_eu(Tiles==8?6:8,Tiles==8?6:8)))
void grouped(Launch g) {
    run<Tiles,8,false,Map>(g);
}

// One lane per expert. Emit a compact list in expert order on the caller's
// stream so a graph replay can see completely different routing decisions.
__global__ void route(const int32_t* offsets, unsigned experts, unsigned tiles,
                      uint32_t* map) {
    __shared__ unsigned prefix[256];
    unsigned i=threadIdx.x;
    unsigned begin=i<experts ? offsets[i] : 0;
    unsigned end=i<experts ? offsets[i+1] : 0;
    unsigned step=16*tiles;
    unsigned count=(end-begin+step-1)/step;
    prefix[i]=count;
    __syncthreads();
    for (unsigned delta=1;delta<256;delta*=2) {
        unsigned add=i<delta ? 0 : prefix[i-delta];
        __syncthreads();
        prefix[i]+=add;
        __syncthreads();
    }
    if (i==255) map[0]=prefix[255];
    unsigned slot=prefix[i]-count;
    for (unsigned at=begin;at<end;at+=step,++slot) {
        unsigned m=min(step,end-at);
        map[2*slot+1]=i | (tiles==8 ? m<<16 : 0);
        map[2*slot+2]=at;
    }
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
unsigned tile_count(unsigned rows,unsigned experts) {
    // 0 denotes direct dot/WMMA. The sparse band must match the host:
    // even an expert with two rows rounds differently under a WMMA tile.
    if (rows<=32) return 0;
    if (2*rows<=3*experts) return rows<240 ? 0 : 1;
    return rows>=32*experts ? 8 : 4;
}
template<class T> bool aligned(const T* p, uintptr_t align) {
    return p && !(reinterpret_cast<uintptr_t>(p) % align);
}
#define RC_TRY(call) do {const auto status=(call); if(status!=hipSuccess) return status;} while(0)
}

extern "C" int rcptc_create(rcptc_plan** out,uint32_t n,uint32_t k,uint32_t experts,
                            const int32_t* offsets,const uint32_t* w,const float* s) {
    return rcptc_create_strided(out,n,k,experts,offsets,w,n*k/8,s,n+k/128);
}

extern "C" int rcptc_create_strided(rcptc_plan** out,uint32_t n,uint32_t k,uint32_t experts,
                                    const int32_t* offsets,const uint32_t* w,uint32_t w_stride,
                                    const float* s,uint32_t s_stride) {
    if (!out) return hipErrorInvalidValue;
    *out=nullptr;
    if (!experts || experts>256 || w_stride<size_t(n)*k/8 || w_stride%4 || s_stride<size_t(n)+k/128 ||
        !aligned(w,16) || !aligned(s,4)) return hipErrorInvalidValue;
    const uint32_t* weights[256];
    const float* scales[256];
    for (unsigned i=0;i<experts;++i) {
        weights[i]=w+size_t(i)*w_stride;
        scales[i]=s+size_t(i)*s_stride;
    }
    return rcptc_create_indexed(out,n,k,experts,offsets,weights,scales);
}

extern "C" int rcptc_create_indexed(rcptc_plan** out,uint32_t n,uint32_t k,uint32_t experts,
                                   const int32_t* offsets,const uint32_t* const* weights,
                                   const float* const* scales) try {
    if (!out) return hipErrorInvalidValue;
    *out=nullptr;
    const bool shape=(n==2048 && (k==256 || k==512)) ||
                     ((n==512 || n==1024) && k==2048);
    if (!shape || !experts || experts>256 || (offsets && offsets[0]!=0) ||
        !weights || !scales) return hipErrorInvalidValue;
    for (unsigned i=0;i<experts;++i)
        if (!aligned(weights[i],16) || !aligned(scales[i],4) ||
            (offsets && offsets[i]>offsets[i+1])) return hipErrorInvalidValue;
    const unsigned rows=offsets ? offsets[experts] : 0;
    if ((offsets && !rows) || rows>1048576) return hipErrorInvalidValue;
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
    plan->tiles=tile_count(rows,experts);
    std::vector<uint32_t> map{0};
    if (plan->tiles!=0) {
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
        ptr[index]=weights[i];
        ptr[index+2*stride]=scales[i];
    }
    const size_t tp=ptr.size()*sizeof(void*), op=(experts+1)*sizeof(int32_t);
    std::vector<uint8_t> tmp(tp+op+map.size()*sizeof(uint32_t));
    std::memcpy(tmp.data(),ptr.data(),tp);
    if (offsets) std::memcpy(tmp.data()+tp,offsets,op);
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

namespace {
unsigned max_spans(unsigned rows,unsigned experts,unsigned tiles) {
    // sum ceil(rows_i/step) <= ceil(rows/step) + experts - 1.
    return (rows-1)/(16*tiles)+experts;
}
int enqueue(const rcptc_plan* plan,const int8_t* x,const float* xs,uint16_t* y,
            void* stream,unsigned rows=0,const int32_t* offsets=nullptr,void* scratch=nullptr,bool uniform=false) {
    if (!plan || !aligned(x,8) || !aligned(xs,4) || !aligned(y,16)) return hipErrorInvalidValue;
    int device;
    RC_TRY(hipGetDevice(&device));
    if (device!=plan->device) return hipErrorInvalidDevice;
    auto g=plan->args;
    g.x=x; g.xs=xs; g.y=y;
    const auto q=static_cast<hipStream_t>(stream);
    unsigned tiles=plan->tiles, spans=plan->spans;
    if (offsets) {
        g.T=rows;
        g.off=offsets;
        tiles=uniform ? 0 : tile_count(rows,g.n_expert);
        spans=rows;
        if (tiles!=0) {
            spans=max_spans(rows,g.n_expert,tiles);
            auto* map=static_cast<uint32_t*>(scratch);
            rcptc_device::route<<<1,256,0,q>>>(offsets,g.n_expert,tiles,map);
            RC_TRY(hipGetLastError());
            g.map=map;
        }
    }
    if (uniform || g.x_ld!=256) {
        const dim3 wide(g.y_ld/64, std::min(g.T,32768u), (g.T+32767)/32768);
        if (uniform) rcptc_device::projected<true><<<wide,128,0,q>>>(g);
        else rcptc_device::projected<false><<<wide,128,0,q>>>(g);
        return hipGetLastError();
    }
    const dim3 grid(16,spans);
    using rcptc_device::grouped;
    if (tiles==0) grouped<1,false><<<grid,256,0,q>>>(g);
    else if (tiles==1) grouped<1,true><<<grid,256,0,q>>>(g);
    else if (tiles==4) grouped<4,true><<<grid,256,0,q>>>(g);
    else grouped<8,true><<<grid,256,0,q>>>(g);
    return hipGetLastError();
}

} // namespace

extern "C" int rcptc_run(const rcptc_plan* plan,const int8_t* x,const float* xs,uint16_t* y,
                         void* stream) {
    if (!plan || !plan->args.T) return hipErrorInvalidValue;
    return enqueue(plan,x,xs,y,stream);
}
extern "C" size_t rcptc_workspace_size(const rcptc_plan* plan,uint32_t rows) {
    if (!plan || !rows || rows>1048576) return SIZE_MAX;
    unsigned experts=plan->args.n_expert;
    unsigned tiles=tile_count(rows,experts);
    if (tiles==0) return 0;
    return sizeof(uint32_t)*(1+2*max_spans(rows,experts,tiles));
}
extern "C" int rcptc_run_routed(const rcptc_plan* plan,uint32_t rows,const int32_t* offsets,
                                const int8_t* x,const float* xs,uint16_t* y,
                                void* scratch,size_t bytes,void* stream) {
    size_t need=rcptc_workspace_size(plan,rows);
    if (need==SIZE_MAX || bytes<need || (need && !aligned(scratch,4)) || !aligned(offsets,4))
        return hipErrorInvalidValue;
    return enqueue(plan,x,xs,y,stream,rows,offsets,scratch);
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

extern "C" int rcptc_transform(const uint16_t* src,int8_t* x,float* scales,uint32_t rows,
                               uint32_t k,int gated,void* stream) {
    if (!aligned(src,2) || !x || !aligned(scales,4) || !rows || rows>1048576 ||
        (gated!=0 && gated!=1) || (gated ? (k!=256 && k!=512) : k!=2048))
        return hipErrorInvalidValue;
    rcptc_device::transform<<<rows*(k/128),128,0,static_cast<hipStream_t>(stream)>>>(
        src,x,scales,k,gated);
    return hipGetLastError();
}

extern "C" int rcptc_combine(const uint16_t* down,const int32_t* inverse,const float* weights,
                             float* out,uint32_t tokens,void* stream) {
    if (!aligned(down,2) || !aligned(inverse,4) || !aligned(weights,4) ||
        !aligned(out,4) || !tokens || tokens>65535) return hipErrorInvalidValue;
    rcptc_device::combine<<<dim3(8,tokens),256,0,static_cast<hipStream_t>(stream)>>>(
        down,inverse,weights,out);
    return hipGetLastError();
}

extern "C" int rcptc_run_uniform(const rcptc_plan* plan,uint32_t rows,const int32_t* offsets,
                                  const int8_t* x,const float* xs,uint16_t* y,void* stream) {
    if (rcptc_workspace_size(plan,rows)==SIZE_MAX || !aligned(offsets,4)) return hipErrorInvalidValue;
    return enqueue(plan,x,xs,y,stream,rows,offsets,nullptr,true);
}
