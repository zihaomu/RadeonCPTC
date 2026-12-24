// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "ops.hpp"
namespace direct {
// Stable top-8. Unlike a host-side expert list, all routing decisions are data
// and can change at each graph replay without altering the launch sequence.
__global__ void route(const B* logits,int* ids,float* gates) {
    int t=threadIdx.x,r=blockIdx.x;
    float x=f(logits[r*256+t]);
    float peak=0,sum=0,weight[8];
    for(int j=0;j<8;j++) {
        float winner=reduce<true>(x);
        int id=-int(reduce<true>(x==winner?-float(t):-256.f));
        if(j==0) peak=winner;
        weight[j]=expf(winner-peak);
        sum+=weight[j];
        if(t==0) ids[r*8+j]=id;
        if(t==id) x=-INFINITY;
    }
    if(t<8) gates[r*8+t]=weight[t]/sum;
}
__global__ void bin_routes(const int* ids,int* ends,int* inverse,int rows) {
    __shared__ int cursor[256],scan[256];
    int t=threadIdx.x;
    scan[t]=0;
    __syncthreads();
    for(int j=t;j<rows;j+=256) atomicAdd(&scan[ids[j]],1);
    __syncthreads();
    for(int i=1;i<256;i*=2) {
        int s=scan[t]+(t>=i?scan[t-i]:0);
        __syncthreads();
        scan[t]=s;
        __syncthreads();
    }
    ends[t]=scan[t];
    cursor[t]=t?scan[t-1]:0;
    __syncthreads();
    for(int j=t;j<rows;j+=256) inverse[j]=atomicAdd(&cursor[ids[j]],1);
}
__global__ void distribute(const B* x,const int* inverse,B* sorted) {
    int j=blockIdx.x,t=threadIdx.x;
    reinterpret_cast<Vec*>(sorted)[inverse[j]*256+t]=reinterpret_cast<const Vec*>(x)[j/8*256+t];
}
__global__ void protected_mv(const B* x,Matrix w,B* out,const int* ends,int e) {
    int r=(e?ends[e-1]:0)+blockIdx.y;
    if(r>=ends[e]) return;
    int j=blockIdx.x*8+threadIdx.x/32;
    float sum=dot(x+r*w.k,w.data+j*w.k,w.k);
    if(threadIdx.x%32==0) out[r*w.n+j]=b(sum);
}
__global__ void gated(const B* x,B* out,const int* ends,int e) {
    int r=blockIdx.y;
    if(ends) {
        r+=e?ends[e-1]:0;
        if(r>=ends[e]) return;
    }
    int i=blockIdx.x*256+threadIdx.x;
    out[r*512+i]=b(roundb(silu(f(x[r*1024+i])))*f(x[r*1024+512+i]));
}
__global__ void combine_experts(const B* routed,const int* inverse,const float* gates,
                                const B* shared,const B* gate,float* output) {
    int i=blockIdx.x*256+threadIdx.x,row=i/2048;
    float sum=0;
    for(int j=row*8;j<row*8+8;j++)
        sum+=gates[j]*f(routed[inverse[j]*2048+i%2048]);
    output[i]=sum+f(shared[i])*sigmoid(f(gate[row]));
}
// One wave computes two rows of a single expert. Each 16-lane group
// evaluates one complete 128-channel block, so the integer dot product and
// the order of the FP32 block accumulation agree with the WMMA path.
template<int N,int K>
__global__ void expert_mv(Expert bank,const int* ids,const int* inverse,
                          const I* x,const float* xs,B* y) {
    int r=inverse[blockIdx.y], expert=ids[blockIdx.y];
    int lane=threadIdx.x%16,col=blockIdx.x*8+threadIdx.x/16;
    auto codes=bank.codes+size_t(expert)*N*K/8;
    auto scale=bank.scales+expert*(N+K/128);
    auto lut=bank.book;
    float acc=0;
#pragma unroll 2
    for(int g=0;g<K/128;g++) {
        int offset=g*16+lane;
        unsigned w[4];
#pragma unroll
        for(int i=0;i<4;i++)
            w[i]=codes[((col&~127)|((col-i)&127))*(K/8)+offset];
        auto input=reinterpret_cast<const rcptc_device::i2v*>(x+r*K)[offset];
        int prod=0;
#pragma unroll
        for(int j=0;j<2;j++) {
            unsigned word=0;
#pragma unroll
            for(int i=0;i<4;i++) {
                int shift=16*j+4*i;
                unsigned state=((w[0]>>shift)&15u)|(((w[1]>>shift)&15u)<<4)
                             |(((w[2]>>shift)&15u)<<8)|(((w[3]>>shift)&15u)<<12);
                word|=unsigned(U(lut[state]))<<(8*i);
            }
            prod=__builtin_amdgcn_sudot4(true,int(word),true,input[j],prod,false);
        }
#pragma unroll
        for(int d=8;d;d/=2) prod+=__shfl_xor(prod,d,16);
        acc+=prod*(xs[r*(K/128)+g]*scale[N+g]);
    }
    if(!lane) y[r*N+col]=b(acc*scale[col]);
}
inline void quantized(hipStream_t s,Expert bank,const int* ends,int rows,int n,int k,
                      const I* quant,const float* scales,B* y) {
    check(rcptc_expert4(ends,bank.codes,bank.scales,bank.book,quant,scales,y,n,k,rows,s));
}
inline void moe(Math& op,const Layer& l,const B* x,float* y,int m) {
    auto& buf=op.scratch;
    Mark mark(buf);
    auto s=op.s;
    int rows=m*8;
    auto ids=buf.take<int>(rows);
    auto inverse=buf.take<int>(rows);
    auto gates=buf.take<float>(rows);
    auto ends=buf.take<int>(256);
    auto logits=op.proj(x,l.get("ffn_gate_inp"),m);
    route<<<m,256,0,s>>>(logits,ids,gates);
    bin_routes<<<1,256,0,s>>>(ids,ends,inverse,rows);
    auto src=buf.take<B>(rows*2048);
    auto gu=buf.take<B>(rows*1024);
    auto result=buf.take<B>(rows*2048);
    auto tmp=buf.take<B>(rows*512);
    auto a=buf.take<I>(rows*2048);
    auto scales=buf.take<float>(rows*16);
    distribute<<<rows,256,0,s>>>(x,inverse,src);
    check(rcptc_transform(src,a,scales,rows,2048,false,s));
    if(m==1) expert_mv<1024,2048><<<dim3(128,8),128,0,s>>>(l.gu,ids,inverse,a,scales,gu);
    else quantized(s,l.gu,ends,rows,1024,2048,a,scales,gu);
    check(rcptc_transform(gu,a,scales,rows,512,true,s));
    if(m==1) expert_mv<2048,512><<<dim3(256,8),128,0,s>>>(l.down,ids,inverse,a,scales,result);
    else quantized(s,l.down,ends,rows,2048,512,a,scales,result);
    // One route per expert per token at most. Empty protected runs exit on
    // the device. The unquantized branch must use the original BF16 input.
    for(int e:l.protected_ids) {
        auto name=std::to_string(e);
        protected_mv<<<dim3(128,m),256,0,s>>>(src,l.get("p"+name),gu,ends,e);
        gated<<<dim3(2,m),256,0,s>>>(gu,tmp,ends,e);
        protected_mv<<<dim3(256,m),256,0,s>>>(tmp,l.get("d"+name),result,ends,e);
    }
    auto pair=op.proj(x,l.get("ffn_gate_up_shexp"),m);
    gated<<<dim3(2,m),256,0,s>>>(pair,tmp,nullptr,0);
    auto shared=op.proj(tmp,l.get("ffn_down_shexp"),m);
    auto gate=op.proj(x,l.get("ffn_gate_shexp"),m);
    combine_experts<<<m*8,256,0,s>>>(result,inverse,gates,shared,gate,y);
}
}
