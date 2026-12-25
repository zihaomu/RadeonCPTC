// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "peer.hpp"

namespace direct {
// Draft-only W4A8. A wave packs 128 weights as signed nibbles with one
// FP32 scale. The verifier never consumes this approximate projection.
__global__ void pack_proposal(const B* source,unsigned short* packed,float* scales) {
    int group=blockIdx.x*8+threadIdx.x/32,lane=threadIdx.x%32;
    int start=group*128+lane*4;
    float peak=0;
    for(int i=0;i<4;i++) peak=fmaxf(peak,fabsf(f(source[start+i])));
    for(int d=16;d;d/=2) peak=fmaxf(peak,__shfl_xor(peak,d,32));
    float scale=peak/7.f;
    if(!lane) scales[group]=scale;
    unsigned word=0;
    for(int i=0;i<4;i++) {
        float x=scale>0?f(source[start+i])/scale:0;
        int q=int(fminf(7.f,fmaxf(-7.f,nearbyintf(x))));
        word|=(unsigned(q)&15)<<(4*i);
    }
    packed[start/4]=word;
}
// W2A8. Fit a symmetric four-level codebook per 128-channel group.
// Only draft proposals see this representation. Zero groups keep scale zero.
__global__ void pack_proposal2(const B* source,U* packed,float* scales) {
    int group=blockIdx.x*8+threadIdx.x/32,lane=threadIdx.x%32;
    int index=group*32+lane;
    float v[4],peak=0;
    for(int i=0;i<4;i++) {
        v[i]=f(source[index*4+i]);
        peak=fmaxf(peak,fabsf(v[i]));
    }
    for(int d=16;d;d/=2) peak=fmaxf(peak,__shfl_xor(peak,d,32));
    float gain=peak/3.f;
    unsigned word=0;
    for(int step=0;step<3;step++) {
        float numerator=0,denominator=0;
        word=0;
        for(int i=0;i<4;i++) {
            int magnitude=fabsf(v[i])>2*gain?3:1;
            int q=v[i]<0?-magnitude:magnitude;
            numerator+=q*v[i];
            denominator+=q*q;
            word|=unsigned((q+3)/2)<<(2*i);
        }
        gain=wave_sum(numerator)/wave_sum(denominator);
    }
    if(!lane) scales[group]=gain;
    packed[index]=word;
}
template<int Rows,bool Two=false>
__global__ void proposal_logits(const I* x,const float* xs,const unsigned short* weights,
                                const float* scales,B* logits,int n,bool striped=false) {
    int col=blockIdx.x*8+threadIdx.x/32,lane=threadIdx.x%32;
    float sums[Rows]{};
    for(int g=0;g<16;g++) {
        int index=col*512+g*32+lane;
        unsigned w=0;
        if constexpr(Two) {
            unsigned word=reinterpret_cast<const U*>(weights)[index],sel=0;
#pragma unroll
            for(int i=0;i<4;i++) sel|=((word>>(i*2))&3u)<<(8*i);
            w=__builtin_amdgcn_perm(0,0x0301fffdu,sel);
        } else {
            unsigned word=weights[index];
#pragma unroll
            for(int i=0;i<4;i++) w|=(((word>>(i*4))&15)^8u)<<(8*i);
            w=((w|0x80808080u)-0x08080808u)^0x80808080u;
        }
#pragma unroll
        for(int r=0;r<Rows;r++) {
            int a=reinterpret_cast<const int*>(x+r*2048)[g*32+lane];
            int acc=__builtin_amdgcn_sudot4(true,int(w),true,a,0,false);
            sums[r]+=acc*scales[col*16+g];
        }
    }
    for(int r=0;r<Rows;r++) {
        float y=wave_sum(sums[r])*xs[r];
        if(!lane) logits[r*n+(striped?vocab_address(col):col)]=b(y);
    }
}

struct ProposalHead {
    Arena storage;
    unsigned short* weights;
    float* scales;
    int n;
    bool striped,two;
    ProposalHead(Matrix lm,Peer* peer,bool q2=false):
        storage(size_t(lm.n)*(peer?2:1)*(q2?576:1088)+512),n(lm.n*(peer?2:1)),
        striped(peer && peer->striped),two(q2) {
        require(lm.k==2048 && lm.n%8==0,"bad draft vocabulary");
        weights=storage.take<unsigned short>(size_t(n)*(two?256:512));
        scales=storage.take<float>(n*16);
        auto pack=[&](const B* src,int base,int count) {
            if(two) pack_proposal2<<<count*2,256>>>(src,reinterpret_cast<U*>(weights)+base*512,scales+base*16);
            else pack_proposal<<<count*2,256>>>(src,weights+base*512,scales+base*16);
            check(hipGetLastError());
        };
        pack(lm.data,0,lm.n);
        if(peer) {
            // Stage only a strip of the remote BF16 shard at a time.
            constexpr int strip=2048;
            Arena staging(strip*4096);
            auto tmp=staging.take<B>(strip*2048);
            for(int i=0;i<lm.n;i+=strip) {
                int count=std::min(strip,lm.n-i),start=i+lm.n;
                check(hipMemcpyPeerAsync(tmp,0,peer->worker->lm.data+i*2048,1,count*4096,nullptr));
                pack(tmp,start,count);
            }
            check(hipStreamSynchronize(nullptr));
        }
        check(hipStreamSynchronize(nullptr));
    }
    B* project(Math& op,const B* x,int rows) const {
        require(rows==1 || rows==3 || rows==5 || rows==7,"bad draft width");
        auto out=op.scratch.take<B>(rows*n);
        auto values=op.scratch.take<I>(rows*2048);
        auto gain=op.scratch.take<float>(rows);
        quantize_rows<<<rows,256,0,op.s>>>(x,values,gain,2048);
        auto run=[&](auto width) {
            constexpr int count=decltype(width)::value;
            if(two) proposal_logits<count,true><<<n/8,256,0,op.s>>>(values,gain,weights,scales,out,n,striped);
            else proposal_logits<count><<<n/8,256,0,op.s>>>(values,gain,weights,scales,out,n,striped);
        };
        if(rows==1) run(std::integral_constant<int,1>{});
        else if(rows==3) run(std::integral_constant<int,3>{});
        else if(rows==5) run(std::integral_constant<int,5>{});
        else run(std::integral_constant<int,7>{});
        check(hipGetLastError());
        return out;
    }
};
}
