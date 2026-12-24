// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "ops.hpp"
#include "peer.hpp"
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
        sum+=gates[j]*f(routed[(inverse?inverse[j]:j)*2048+i%2048]);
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
template<int N,int K>
__global__ void cached_mv(Expert bank,const int* ids,const int* inverse,
                          const I* x,const float* xs,B* y,int pitch) {
    int r=inverse[blockIdx.y], expert=ids[blockIdx.y];
    int lane=threadIdx.x%16,col=blockIdx.x*8+threadIdx.x/16;
    auto w=reinterpret_cast<const rcptc_device::i2v*>(bank.cache+(expert*N+col)*K);
    auto a=reinterpret_cast<const rcptc_device::i2v*>(x+r*K);
    auto scale=bank.scales+expert*(N+K/128);
    float acc=0;
#pragma unroll
    for(int g=0;g<K/128;g++) {
        int i=g*16+lane;
        int v=__builtin_amdgcn_sudot4(true,w[i][0],true,a[i][0],0,false);
        v=__builtin_amdgcn_sudot4(true,w[i][1],true,a[i][1],v,false);
#pragma unroll
        for(int d=8;d;d/=2) v+=__shfl_xor(v,d,16);
        acc+=v*(xs[r*(K/128)+g]*scale[N+g]);
    }
    if(!lane) y[r*pitch+col]=b(acc*scale[col]);
}

template<int N>
__global__ void join_rows(B* dst,const B* second) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    reinterpret_cast<Vec*>(dst)[(i/(N/8)*2+1)*(N/8)+i%(N/8)]=reinterpret_cast<const Vec*>(second)[i];
}

template<int N,int K>
inline void parallel_experts(Math& op,Peer& peer,Expert here,Expert there,int rows,
                             int* ids,int* inverse,int* ends,Tile* tiles,I* x,float* xs,B* y) {
    Mark saved(op.scratch);
    auto incoming=op.scratch.take<B>(size_t(rows)*N);
    auto begin=reinterpret_cast<U*>(ids);
    size_t bytes=reinterpret_cast<U*>(x+rows*K)-begin;
    require(bytes<=peer.capacity,"TP2 packet overflow");
    auto& worker=*peer.worker;
    auto mirror=[&](auto p) {
        auto delta=reinterpret_cast<U*>(p)-begin;
        return reinterpret_cast<decltype(p)>(static_cast<U*>(worker.packet.ptr)+delta);
    };
    auto project=[&](Expert bank,B* dest,hipStream_t stream,bool remote) {
        auto map=[&](auto ptr) {return remote?mirror(ptr):ptr;};
        int pitch=remote?N:2*N;
        if(rows<=32) {
            cached_mv<N,K><<<dim3(N/8,rows),128,0,stream>>>(bank,map(ids),map(inverse),
                                                           map(x),map(xs),dest,pitch);
        } else {
            tile_mm<N,K,true>(stream,map(ends),map(tiles),rows,bank,map(x),map(xs),dest,pitch);
        }
        check(hipGetLastError());
    };
    peer.ready.record(op.s);
    project(here,y,op.s,false);
    {
        OnPeer guard;
        auto stream=worker.stream.s;
        peer.ready.wait(stream);
        check(hipMemcpyPeerAsync(worker.packet.ptr,1,begin,0,bytes,stream));
        project(there,worker.output,stream,true);
        check(hipMemcpyPeerAsync(incoming,0,worker.output,1,rows*N*sizeof(B),stream));
        worker.done.record(stream);
    }
    worker.done.wait(op.s);
    join_rows<N><<<rows*N/(8*128),128,0,op.s>>>(y,incoming);
    peer.calls++;
    peer.bytes+=bytes+rows*N*sizeof(B);
}
template<int N,int K>
inline void prompt_mm(Math& op,const int* ends,const Tile* tiles,int rows,Expert bank,
                      const I* x,const float* xs,B* y) {
    if(op.temp_weights && rows>=8*256) {
        bank.cache=op.temp_weights;
        materialize<<<dim3(N*K/8/256,256),256,0,op.s>>>(bank.codes,bank.book,bank.cache,K,ends);
        tile_mm<N,K,true>(op.s,ends,tiles,rows,bank,x,xs,y);
    } else {
        tile_mm<N,K,false>(op.s,ends,tiles,rows,bank,x,xs,y);
    }
}

inline void moe(Math& op,const Layer& l,const B* x,float* y,int m,Peer* peer=nullptr) {
    auto& buf=op.scratch;
    Mark mark(buf);
    auto s=op.s;
    int rows=m*8;
    auto ids=buf.take<int>(rows);
    auto inverse=buf.take<int>(rows);
    auto ends=buf.take<int>(256);
    auto tiles=buf.take<Tile>(1+tile_capacity(rows));
    auto scales=buf.take<float>(rows*16);
    auto a=buf.take<I>(rows*2048);
    auto gates=buf.take<float>(rows);
    auto logits=op.proj(x,l.get("ffn_gate_inp"),m);
    route<<<m,256,0,s>>>(logits,ids,gates);
    bin_routes<<<1,256,0,s>>>(ids,ends,inverse,rows);
    if(m>1) pack_tiles<<<1,256,0,s>>>(ends,tiles);
    auto src=buf.take<B>(rows*2048);
    auto gu=buf.take<B>(rows*1024);
    auto result=buf.take<B>(rows*2048);
    auto tmp=buf.take<B>(rows*512);
    distribute<<<rows,256,0,s>>>(x,inverse,src);
    check(rcptc_transform(src,a,scales,rows,2048,false,s));
    if(peer) parallel_experts<512,2048>(op,*peer,l.gu,l.gu_peer,rows,ids,inverse,ends,tiles,a,scales,gu);
    else if(m==1 || op.strict) expert_mv<1024,2048><<<dim3(128,rows),128,0,s>>>(l.gu,ids,inverse,a,scales,gu);
    else prompt_mm<1024,2048>(op,ends,tiles,rows,l.gu,a,scales,gu);
    check(rcptc_transform(gu,a,scales,rows,512,true,s));
    if(peer) parallel_experts<1024,512>(op,*peer,l.down,l.down_peer,rows,ids,inverse,ends,tiles,a,scales,result);
    else if(m==1 || op.strict) expert_mv<2048,512><<<dim3(256,rows),128,0,s>>>(l.down,ids,inverse,a,scales,result);
    else prompt_mm<2048,512>(op,ends,tiles,rows,l.down,a,scales,result);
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
