// SPDX-License-Identifier: Apache-2.0
// Reference gfx1201 path for the Qwen4-35B-A3B trunk. All pointers are borrowed
// device buffers. The caller owns synchronization, allocation and routing.
#include "wave32.cuh"
#include <algorithm>
namespace rcptc_device {

// The low nibble of each byte is the earlier input channel. Each 128-row
// trellis has its own wrap. Both MAD and CPTC supply an int8 state table.
__device__ inline i2v expand(const unsigned* weights,const int8_t* table,
                            int n,int k,int c) {
    unsigned v[4];
    for(int t=0;t<4;++t)
        v[t]=weights[((n&~127)|((n-t)&127))*(k/8)+c/8];
    i2v result{};
    for(int i=0;i<8;++i) {
        unsigned state=0;
        for(int t=0;t<4;++t) state|=((v[t]>>(4*i))&15u)<<(4*t);
        result[i/4]|=int(unsigned(uint8_t(table[state]))<<((i%4)*8));
    }
    return result;
}

// One wave per 16 x 16 tile. Empty and partial experts require no dummy
// weights. Offsets are the exclusive ends of the 256 sorted expert runs.
__global__ void expert4(const int* ends,const unsigned* codes,const float* scales,
                        const int8_t* table,const int8_t* x,const float* xs,
                        uint16_t* y,int n,int k,int rows) {
    int slot=blockIdx.y+gridDim.y*blockIdx.z;
    if(slot>=rows) return;
    int lo=0,hi=255;
    while(lo<hi) {
        int mid=(lo+hi)/2;
        if(ends[mid]<=slot) lo=mid+1;
        else hi=mid;
    }
    if((slot-(lo ? ends[lo-1] : 0))%16) return;
    int lane=threadIdx.x%32, base=blockIdx.x*64+(threadIdx.x/32)*16;
    int row=slot+frag_c(lane), input=min(row,ends[lo]-1);
    codes+=size_t(lo)*n*k/8;
    scales+=lo*(n+k/128);
    f8v acc{};
    for(int b=0;b<k/128;++b) {
        f8v raw{};
        for(int s=0;s<128;s+=16) {
            int c=b*128+s+frag_k0(lane);
            i2v w=expand(codes,table,base+frag_c(lane),k,c);
            i2v a=*reinterpret_cast<const i2v*>(x+size_t(input)*k+c);
            raw=mma_i8(w,a,raw);
        }
        auto d=__builtin_bit_cast(i8v,raw);
        float scale=xs[size_t(input)*(k/128)+b]*scales[n+b];
        for(int j=0;j<8;++j) acc[j]+=d[j]*scale;
    }
    if(row<ends[lo]) for(int j=0;j<8;++j) {
        int col=base+acc_row(lane,j);
        y[size_t(row)*n+col]=f32_to_bf16(acc[j]*scales[col]);
    }
}

// One wave per output channel keeps 128 FP32 state values in registers.
// Q and K are L2 normalized by the caller. V has two heads per key head.
__device__ inline float sum_wave(float x) {
    for(int s=16;s;s>>=1) x+=__shfl_xor(x,s,32);
    return x;
}
template<int Heads>
__global__ void scan(const float* qk,const float* v,const float* decay,const float* beta,
                     float* state,float* out,int steps) {
    int lane=threadIdx.x%32, row=blockIdx.x*4+threadIdx.x/32, h=row/128;
    float a[4];
    for(int j=0;j<4;++j) a[j]=state[row*128+j*32+lane];
    for(int t=0;t<steps;++t) {
        auto q=qk+t*Heads*128+(h/2)*128+lane;
        float dot=0;
        for(int j=0;j<4;++j) {
            a[j]*=decay[t*Heads+h];
            dot+=a[j]*q[Heads*64+j*32];
        }
        float delta=beta[t*Heads+h]*(v[t*Heads*128+row]-sum_wave(dot));
        float value=0;
        for(int j=0;j<4;++j) {
            a[j]+=delta*q[Heads*64+j*32];
            value+=a[j]*q[j*32];
        }
        value=sum_wave(value);
        if(!lane) out[t*Heads*128+row]=value;
    }
    for(int j=0;j<4;++j) state[row*128+j*32+lane]=a[j];
}
}
extern "C" int rcptc_expert4(const int* ends,const unsigned* codes,const float* scales,
                              const int8_t* table,const int8_t* x,const float* xs,
                              uint16_t* y,int n,int k,int rows,void* stream) {
    if(!ends || !codes || !scales || !table || !x || !xs || !y || rows<1 || rows>1048576 ||
       !((n==2048 && (k==512 || k==256)) || (n==1024 && k==512) || (k==2048 && (n==1024 || n==512))))
        return hipErrorInvalidValue;
    dim3 grid(n/64,std::min(rows,32768),(rows+32767)/32768);
    rcptc_device::expert4<<<grid,128,0,static_cast<hipStream_t>(stream)>>>
        (ends,codes,scales,table,x,xs,y,n,k,rows);
    return hipGetLastError();
}
extern "C" int rcptc_gdn(const float* qk,const float* v,const float* decay,const float* beta,
                          float* state,float* out,int steps,void* stream) {
    if(!qk || !v || !decay || !beta || !state || !out || steps<1 || steps>32768)
        return hipErrorInvalidValue;
    rcptc_device::scan<32><<<1024,128,0,static_cast<hipStream_t>(stream)>>>
        (qk,v,decay,beta,state,out,steps);
    return hipGetLastError();
}

namespace rcptc_device {
// The first three dilated rows are history. Write a separate output so callers
// may commit the new history only when the complete step succeeds.
__global__ void causal4(const float* data,const float* kernel,float* y,int stride) {
    int i=blockIdx.x*256+threadIdx.x;
    auto w=kernel+(i%8192)*4;
    float v=data[i]*w[0];
    for(int j=1;j<4;++j) v+=data[i+j*stride*8192]*w[j];
    y[i]=v/(1.f+expf(-v));
}

__global__ void rotate256(const float* x,const float* sign,float* out,int post) {
    __shared__ float tmp[256];
    unsigned t=threadIdx.x, i=blockIdx.x*256+t;
    float v=x[i]*(post?1.f:sign[t]);
    for(unsigned j=1;j<256;j<<=1) {
        tmp[t]=v;
        __syncthreads();
        float other=tmp[t^j];
        v=t&j?other-v:v+other;
        __syncthreads();
    }
    out[i]=(v/16.f)*(post?sign[t]:1.f);
}
}

extern "C" int rcptc_causal4(const float* x,const float* w,float* y,int rows,int stride,void* stream) {
    if(!x || !w || !y || rows<1 || rows>32768 || (stride!=1 && stride!=3))
        return hipErrorInvalidValue;
    rcptc_device::causal4<<<rows*32,256,0,static_cast<hipStream_t>(stream)>>>(x,w,y,stride);
    return hipGetLastError();
}
extern "C" int rcptc_rotate256(const float* x,const float* sign,float* out,int groups,int post,void* stream) {
    if(!x || !sign || !out || groups<1 || groups>524288 || (post!=0 && post!=1))
        return hipErrorInvalidValue;
    rcptc_device::rotate256<<<groups,256,0,static_cast<hipStream_t>(stream)>>>(x,sign,out,post);
    return hipGetLastError();
}

extern "C" int rcptc_gdn_half(const float* qk,const float* v,const float* decay,const float* beta,
                               float* state,float* out,int steps,void* stream) {
    if(!qk || !v || !decay || !beta || !state || !out || steps<1 || steps>32768)
        return hipErrorInvalidValue;
    rcptc_device::scan<16><<<512,128,0,static_cast<hipStream_t>(stream)>>>
        (qk,v,decay,beta,state,out,steps);
    return hipGetLastError();
}
