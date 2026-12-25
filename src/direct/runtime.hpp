// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "pool.hpp"
#include "../rad.hpp"
#include "../hip/wave32.cuh"
#include "radeoncptc/hip.h"
#include <hip/hip_fp16.h>
#include <rocblas/rocblas.h>
#include <array>
#include <chrono>
#include <cmath>
#include <cstring>
#include <cstdlib>
#include <iostream>
#include <memory>
#include <string>
#include <unordered_map>

// Existing RadeonCPTC WMMA kernel for sorted expert rows.
extern "C" int rcptc_expert4(const int*,const unsigned*,const float*,const int8_t*,
                             const int8_t*,const float*,uint16_t*,int,int,int,void*);
namespace direct {
using B=uint16_t;
using U=uint8_t;
using I=int8_t;
using Clock=std::chrono::steady_clock;
inline void check(int status) {
    if(status) throw std::runtime_error(std::string("HIP: ")+hipGetErrorString(hipError_t(status)));
}
inline void blas(rocblas_status status) {
    if(status!=rocblas_status_success)
        throw std::runtime_error("rocBLAS error "+std::to_string(int(status)));
}
struct Stream {
    hipStream_t s{};
    Stream() {check(hipStreamCreateWithFlags(&s,hipStreamNonBlocking));}
    ~Stream() {(void)hipStreamDestroy(s);}
    void wait() {check(hipStreamSynchronize(s));}
    Stream(const Stream&)=delete;
};

struct Allocation {
    void* ptr=nullptr;
    Allocation()=default;
    Allocation(const Allocation&)=delete;
    ~Allocation() {if(ptr) (void)hipFree(ptr);}
    void allocate(size_t bytes) {require(!ptr,"duplicate allocation");check(hipMalloc(&ptr,bytes));}
};

// Pointers are stable for the lifetime of the model. The scratch arena is
// rewound only on one ordered stream, never across simultaneously live steps.
struct Arena {
    Allocation owner;
    size_t used=0,capacity;
    explicit Arena(size_t bytes):capacity(bytes) {owner.allocate(bytes);}
    template<class T> T* take(size_t n) {
        auto start=(used+255)&~size_t(255);
        require(start<=capacity && n<=(capacity-start)/sizeof(T),"arena exhausted");
        used=start+n*sizeof(T);
        return reinterpret_cast<T*>(static_cast<U*>(owner.ptr)+start);
    }
    template<class T> T* upload(const void* data, size_t count) {
        auto p=take<T>(count);
        check(hipMemcpy(p,data,count*sizeof(T),hipMemcpyHostToDevice));
        return p;
    }
};
struct Mark {
    Arena& pool;
    size_t start;
    explicit Mark(Arena& a): pool(a),start(a.used) {}
    ~Mark() {pool.used=start;}
};
inline std::string option(const char* key) {
    const char* value=std::getenv(key);
    return value?value:"";
}
inline bool enabled(const char* key) {
    auto v=option(key);
    require(v.empty() || v=="0" || v=="1",key);
    return v=="1";
}
struct QuantInput {
    alignas(16) I values[4*8192];
    float scale[4];
};
struct Matrix {
    B* data=nullptr;
    int n=0,k=0;
    I* packed=nullptr;
    float* scale=nullptr;
    QuantInput* workspace=nullptr;
};
struct Expert {
    unsigned* codes;
    float* scales;
    I* book;
    I* cache=nullptr;
};
struct Layer {
    bool local_experts=false;
    bool striped_experts=false;
    int gate_offset=0;
    std::unordered_map<std::string,Matrix> w;
    B *draft_gu=nullptr,*draft_down=nullptr;
    Expert gu{},down{},gu_peer{},down_peer{};
    std::vector<int> protected_ids;
    Matrix get(const std::string& name) const {return w.at(name);}
};
struct Model {
    Matrix embed,lm;
    Layer layers[40],final,draft;
    const U* table;
    int64_t mult[3],vocab[16],offset[16];
    B decode[256];
};
struct Step {
    int slot,pos;
};
struct KVPage {
    U kv[page_size][2][260];
    B index[page_size/4][128];
};
struct KV {
    KVPage* pages;
    const int* map;
    const Step* step;
    B* tail;
    int stride;
    int offset=0; // row offset within an already appended prompt chunk
    int tail_size=8;
    __device__ KVPage& page(int position) const {
        return pages[map[step->slot*stride+position/page_size]];
    }
};
__device__ inline float f(B x) {return __uint_as_float(unsigned(x)<<16);}
__device__ inline B b(float v) {return rcptc_device::f32_to_bf16(v);}
__device__ inline float roundb(float v) {return f(b(v));}
__device__ inline float sigmoid(float x) {return 1.f/(1.f+expf(-x));}
__device__ inline float silu(float x) {return x*sigmoid(x);}
__device__ inline float wave_sum(float x) {
    for(int d=16;d;d/=2) x+=__shfl_xor(x,d,32);
    return x;
}
template<bool Maximum=false>
__device__ inline float reduce(float x) {
    __shared__ float shared[32];
    int t=threadIdx.x;
    for(int d=16;d;d/=2) {
        float v=__shfl_xor(x,d,32);
        x=Maximum?fmaxf(v,x):x+v;
    }
    if(!(t%32)) shared[t/32]=x;
    __syncthreads();
    x=t%32<int(blockDim.x/32)?shared[t%32]:(Maximum?-INFINITY:0.f);
    for(int d=16;d;d/=2) {
        float v=__shfl_xor(x,d,32);
        x=Maximum?fmaxf(v,x):x+v;
    }
    __syncthreads();
    return x;
}
template<int N>
__device__ inline float fwht(float x,float* buf) {
    int t=threadIdx.x;
    for(int i=1;i<N;i*=2) {
        buf[t]=x;
        __syncthreads();
        float other=buf[t^i];
        x=(t&i)?other-x:x+other;
        __syncthreads();
    }
    return x;
}
}
