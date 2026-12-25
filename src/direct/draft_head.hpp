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
template<int Rows>
__global__ void proposal_logits(const I* x,const float* xs,const unsigned short* weights,
                                const float* scales,B* logits,int n,bool striped=false) {
    int col=blockIdx.x*8+threadIdx.x/32,lane=threadIdx.x%32;
    float sums[Rows]{};
    for(int g=0;g<16;g++) {
        unsigned word=weights[col*512+g*32+lane],w=0;
#pragma unroll
        for(int i=0;i<4;i++) w|=(((word>>(i*4))&15)^8u)<<(8*i);
        w=((w|0x80808080u)-0x08080808u)^0x80808080u;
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
    bool striped;
    ProposalHead(Matrix lm,Peer* peer):
        storage(size_t(lm.n)*(peer?2:1)*1088+512),n(lm.n*(peer?2:1)),striped(peer && peer->striped) {
        require(lm.k==2048 && lm.n%8==0,"bad draft vocabulary");
        weights=storage.take<unsigned short>(size_t(n)*512);
        scales=storage.take<float>(n*16);
        pack_proposal<<<lm.n*2,256>>>(lm.data,weights,scales);
        check(hipGetLastError());
        if(peer) {
            // Stage only a strip of the remote BF16 shard at a time.
            constexpr int strip=2048;
            Arena staging(strip*4096);
            auto tmp=staging.take<B>(strip*2048);
            for(int i=0;i<lm.n;i+=strip) {
                int count=std::min(strip,lm.n-i),start=i+lm.n;
                check(hipMemcpyPeerAsync(tmp,0,peer->worker->lm.data+i*2048,1,count*4096,nullptr));
                pack_proposal<<<count*2,256>>>(tmp,weights+start*512,scales+start*16);
                check(hipGetLastError());
            }
            check(hipStreamSynchronize(nullptr));
        }
        check(hipStreamSynchronize(nullptr));
    }
    B* project(Math& op,const B* x,int rows) const {
        require(rows==1 || rows==3 || rows==7,"bad draft width");
        auto out=op.scratch.take<B>(rows*n);
        auto values=op.scratch.take<I>(rows*2048);
        auto gain=op.scratch.take<float>(rows);
        quantize_rows<<<rows,256,0,op.s>>>(x,values,gain,2048);
        if(rows==1) proposal_logits<1><<<n/8,256,0,op.s>>>(values,gain,weights,scales,out,n,striped);
        else if(rows==3) proposal_logits<3><<<n/8,256,0,op.s>>>(values,gain,weights,scales,out,n,striped);
        else proposal_logits<7><<<n/8,256,0,op.s>>>(values,gain,weights,scales,out,n,striped);
        check(hipGetLastError());
        return out;
    }
};
}
