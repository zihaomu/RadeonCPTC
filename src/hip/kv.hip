// SPDX-License-Identifier: Apache-2.0
// Gather selected rotated i4r rows directly into the attention operand.
// Only the caller's explicit selection is decoded, including repeated tail IDs.
#include "wave32.cuh"
#include "radeoncptc/hip.h"
#include <hip/hip_fp16.h>

namespace rcptc_device {
template<unsigned Heads>
__global__ void selected(const uint8_t* cache,const int64_t* ids,uint16_t* dst,int length) {
    size_t item=blockIdx.x;
    auto id=ids[item];
    unsigned t=threadIdx.x, head=t/128, pair=t%128;
    if(id<0 || id>=length) {
        for(unsigned i=0; i<4; ++i) dst[item*Heads*512+i*Heads*128+t]=0;
        return;
    }
    auto input=cache+(size_t(id)*Heads+head)*260;
    for(unsigned plane=0;plane<2;++plane) {
        float scale=__half2float(reinterpret_cast<const __half*>(input+256)[plane]);
        unsigned byte=input[128*plane+pair];
        float lo=(int((byte&15)^8)-7.5f)*scale;
        float hi=(int((byte>>4)^8)-7.5f)*scale;
        size_t at=((item*2+plane)*Heads+head)*256+2*pair;
        dst[at]=f32_to_bf16(lo);
        dst[at+1]=f32_to_bf16(hi);
    }
}
}

extern "C" int rcptc_selected_kv(const uint8_t* cache,const int64_t* ids,uint16_t* dst,
                                 int length,int count,void* stream) {
    if(!cache || !ids || !dst || length<1 || length>1048576 || count<1 || count>64*2051)
        return hipErrorInvalidValue;
    rcptc_device::selected<2><<<count,256,0,static_cast<hipStream_t>(stream)>>>(cache,ids,dst,length);
    return hipGetLastError();
}

namespace rcptc_device {
// QSA index queries are FP32 after RoPE. A single lane owns one score, with
// an explicit 128-term FMA chain per head. The same order applies to every
// tile and both devices, regardless of the BLAS workspace or dispatch shape.
__global__ void qsa_scores(const float* q,const uint16_t* keys,float* out,
                           int rows,int groups,int pos) {
    __shared__ float kt[128][33];
    __shared__ float queries[8][4][128];
    int t=threadIdx.x, r=blockIdx.y*8+t/32, g=blockIdx.x*32+t%32;
    for(int i=t;i<4096;i+=256) {
        int k=i%128, key=blockIdx.x*32+i/128;
        kt[k][i/128]=key<groups?__uint_as_float(unsigned(keys[key*128+k])<<16):0.f;
        int row=blockIdx.y*8+i/512;
        queries[i/512][(i/128)%4][k]=row<rows?q[row*512+i%512]:0.f;
    }
    __syncthreads();
    if(r>=rows || g>=groups) return;
    if(g>=(pos+r+1)/4) {
        out[r*groups+g]=-INFINITY;
        return;
    }
    float acc[4]={};
#pragma unroll 8
    for(int i=0;i<128;i++) {
        float a=kt[i][t%32];
#pragma unroll
        for(int h=0;h<4;h++) acc[h]=fmaf(queries[t/32][h][i],a,acc[h]);
    }
    out[r*groups+g]=(fmaxf(acc[0],0.f)+fmaxf(acc[1],0.f))+
                     (fmaxf(acc[2],0.f)+fmaxf(acc[3],0.f));
}
}

extern "C" int rcptc_qsa_scores(const float* q,const uint16_t* keys,float* out,
                                int rows,int groups,int pos,void* stream) {
    if(!q || !keys || !out || rows<1 || rows>64 || pos<0 || pos>1048576-rows ||
       groups<1 || groups!=(pos+rows)/4) return hipErrorInvalidValue;
    dim3 grid((groups+31)/32,(rows+7)/8);
    rcptc_device::qsa_scores<<<grid,256,0,static_cast<hipStream_t>(stream)>>>
        (q,keys,out,rows,groups,pos);
    return hipGetLastError();
}

extern "C" int rcptc_selected_head(const uint8_t* cache,const int64_t* ids,uint16_t* dst,
                                   int length,int count,void* stream) {
    if(!cache || !ids || !dst || length<1 || length>1048576 || count<1 || count>128*2051)
        return hipErrorInvalidValue;
    rcptc_device::selected<1><<<count,128,0,static_cast<hipStream_t>(stream)>>>
        (cache,ids,dst,length);
    return hipGetLastError();
}
