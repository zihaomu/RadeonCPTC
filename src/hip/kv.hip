// SPDX-License-Identifier: Apache-2.0
// Gather selected rotated i4r rows directly into the attention operand.
// Only the caller's explicit selection is decoded, including repeated tail IDs.
#include "wave32.cuh"
#include "radeoncptc/hip.h"
#include <hip/hip_fp16.h>

namespace rcptc_device {
__global__ void selected(const uint8_t* cache,const int64_t* ids,uint16_t* dst,int length) {
    size_t item=blockIdx.x;
    auto id=ids[item];
    unsigned t=threadIdx.x, head=t/128, pair=t%128;
    if(id<0 || id>=length) {
        for(unsigned i=0; i<4; ++i) dst[item*1024+i*256+t]=0;
        return;
    }
    auto input=cache+(size_t(id)*2+head)*260;
    for(unsigned plane=0;plane<2;++plane) {
        float scale=__half2float(reinterpret_cast<const __half*>(input+256)[plane]);
        unsigned byte=input[128*plane+pair];
        float lo=(int((byte&15)^8)-7.5f)*scale;
        float hi=(int((byte>>4)^8)-7.5f)*scale;
        size_t at=((item*2+plane)*2+head)*256+2*pair;
        dst[at]=f32_to_bf16(lo);
        dst[at+1]=f32_to_bf16(hi);
    }
}
}

extern "C" int rcptc_selected_kv(const uint8_t* cache,const int64_t* ids,uint16_t* dst,
                                 int length,int count,void* stream) {
    if(!cache || !ids || !dst || length<1 || length>1048576 || count<1 || count>64*2051)
        return hipErrorInvalidValue;
    rcptc_device::selected<<<count,256,0,static_cast<hipStream_t>(stream)>>>(cache,ids,dst,length);
    return hipGetLastError();
}
