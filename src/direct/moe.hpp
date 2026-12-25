// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "ops.hpp"
#include "peer.hpp"
namespace direct {
// Stable top-8. Unlike a host-side expert list, all routing decisions are data
// and can change at each graph replay without altering the launch sequence.
__global__ void route(const B* logits,int* ids,float* gates,int* identity=nullptr,bool stripe=false) {
    int t=threadIdx.x,r=blockIdx.x;
    float x=f(logits[r*256+t]);
    float peak=0,sum=0,weight[8];
    for(int j=0;j<8;j++) {
        float winner=reduce<true>(x);
        int id=-int(reduce<true>(x==winner?-float(t):-256.f));
        if(j==0) peak=winner;
        weight[j]=expf(winner-peak);
        sum+=weight[j];
        if(t==0) ids[r*8+j]=stripe?stripe_expert(id):id;
        if(t==id) x=-INFINITY;
    }
    if(t<8) {
        gates[r*8+t]=weight[t]/sum;
        if(identity) identity[r*8+t]=r*8+t;
    }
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
__global__ void protected_mv(const B* x,Matrix w,B* out,const int* ends,int e,const int* tokens=nullptr) {
    int r=(e?ends[e-1]:0)+blockIdx.y;
    if(r>=ends[e]) return;
    int j=blockIdx.x*8+threadIdx.x/32;
    float sum=dot(x+(tokens?tokens[r]:r)*w.k,w.data+j*w.k,w.k);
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
                          const I* x,const float* xs,B* y,bool reuse=false) {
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
        auto input=reinterpret_cast<const rcptc_device::i2v*>(x+(reuse?0:r)*K)[offset];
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
        acc+=prod*(xs[(reuse?0:r)*(K/128)+g]*scale[N+g]);
    }
    if(!lane) y[r*N+col]=b(acc*scale[col]);
}
inline void quantized(hipStream_t s,Expert bank,const int* ends,int rows,int n,int k,
                      const I* quant,const float* scales,B* y) {
    check(rcptc_expert4(ends,bank.codes,bank.scales,bank.book,quant,scales,y,n,k,rows,s));
}
template<int N,int K>
__device__ inline B cached_value(Expert bank,const I* x,const float* xs,int expert,int input,int col) {
    int lane=threadIdx.x%16;
    auto w=reinterpret_cast<const rcptc_device::i2v*>(bank.cache+(expert*N+col)*K);
    auto a=reinterpret_cast<const rcptc_device::i2v*>(x+input*K);
    auto scale=bank.scales+expert*(N+K/128);
    float acc=0;
#pragma unroll
    for(int g=0;g<K/128;g++) {
        int i=g*16+lane;
        int v=__builtin_amdgcn_sudot4(true,w[i][0],true,a[i][0],0,false);
        v=__builtin_amdgcn_sudot4(true,w[i][1],true,a[i][1],v,false);
#pragma unroll
        for(int d=8;d;d/=2) v+=__shfl_xor(v,d,16);
        acc+=v*(xs[input*(K/128)+g]*scale[N+g]);
    }
    return b(acc*scale[col]);
}

// One CTA forms one 128-value Down input. First five Hadamard stages
// are wave local. Preserve the checkpoint's unnormalised sign convention.
__device__ inline void gated_group(float gate,float up,I* x,float* scales,int group) {
    int t=threadIdx.x;
    float a=gate/(1.f+expf(-gate))*up;
    for(int h=1;h<32;h*=2) a=__shfl_xor(a,h,32)+((t&h)?-a:a);
    __shared__ float data[128];
    for(int h=32;h<128;h*=2) {
        if(t<128) data[t]=a;
        __syncthreads();
        if(t<128) a=data[t^h]+((t&h)?-a:a);
        __syncthreads();
    }
    float scale=reduce<true>(t<128?fabsf(a):0.f)/127.f;
    if(!t) scales[group]=scale;
    if(t<128) x[group*128+t]=scale>0?I(fminf(127.f,fmaxf(-127.f,nearbyintf(a/scale)))):0;
}

// With N sharding, consume the incoming Up values without interleaving
// them into a full intermediate Gate/Up matrix first.
__global__ void join_gate(const B* gu,const B* other,I* x,float* scales) {
    int c=blockIdx.x*128+threadIdx.x;
    gated_group(f(gu[(c/512)*1024+c%512]),f(other[c]),x,scales,blockIdx.x);
}

// A 16-lane group evaluates 16 outputs. Each lane loads its eight input
// bytes once per 128-channel group. A butterfly reduces all 16 partial
// integer dots to one distinct output per lane. Only the integer tree
// changes: scaled group sums still accumulate in increasing K order.
template<int Bit>
__device__ inline int row_add(int x) {
    return x+__builtin_amdgcn_update_dpp(0,x,0x160+Bit,0xf,0xf,false);
}
__device__ inline int fold_columns(int (&p)[16],int lane) {
#pragma unroll
    for(int j=0;j<16;j++) p[j]=row_add<1>(p[j]);
#pragma unroll
    for(int j=0;j<8;j++) p[j]=row_add<2>((lane&1)?p[j+8]:p[j]);
#pragma unroll
    for(int j=0;j<4;j++) p[j]=row_add<4>((lane&2)?p[j+4]:p[j]);
#pragma unroll
    for(int j=0;j<2;j++) p[j]=row_add<8>((lane&4)?p[j+2]:p[j]);
    return (lane&8)?p[1]:p[0];
}
template<int N,int K>
__device__ inline B expert_columns(Expert bank,const I* x,const float* xs,int e,int r,int base) {
    int lane=threadIdx.x%16;
    auto w=reinterpret_cast<const rcptc_device::i2v*>(bank.cache+(e*N+base)*K);
    auto a=reinterpret_cast<const rcptc_device::i2v*>(x+r*K);
    auto scale=bank.scales+e*(N+K/128);
    float sum=0;
#pragma unroll 1
    for(int g=0;g<K/128;g++) {
        int i=g*16+lane;
        auto v=a[i];
        int p[16];
#pragma unroll
        for(int j=0;j<16;j++) {
            auto bq=w[j*(K/8)+i];
            int acc=__builtin_amdgcn_sudot4(true,bq[0],true,v[0],0,false);
            p[j]=__builtin_amdgcn_sudot4(true,bq[1],true,v[1],acc,false);
        }
        int total=fold_columns(p,lane);
        sum+=total*(xs[r*(K/128)+g]*scale[N+g]);
    }
    return b(sum*scale[base+rcptc_device::red16_row(lane)]);
}

__global__ void tiled_gate(Expert bank,const int* ids,const int* inverse,const I* input,
                           const float* gains,I* x,float* scales,int rank) {
    int route=blockIdx.y,e=ids[route],t=threadIdx.x;
    if(e/128!=rank) return;
    int base=(t/128)*512+blockIdx.x*128+(t%128&~15);
    B v=expert_columns<1024,2048>(bank,input,gains,e%128,route/8,base);
    __shared__ B pair[256];
    pair[(t&~15)+rcptc_device::red16_row(t)]=v;
    __syncthreads();
    gated_group(f(pair[t%128]),f(pair[128+t%128]),x,scales,inverse[route]*4+blockIdx.x);
}

// With expert ownership, no remote values are needed. The BF16 Gate/Up
// results never leave LDS. A second dispatch computes all local Down rows.
__global__ void owned_gate(Expert bank,const int* ids,const int* inverse,const I* input,
                           const float* gains,I* x,float* scales,int rank) {
    int index=blockIdx.y,expert=ids[index],t=threadIdx.x;
    if(expert/128!=rank) return;
    __shared__ B pair[256];
    for(int j=t/16;j<256;j+=16) {
        int col=(j/128)*512+blockIdx.x*128+j%128;
        B value=cached_value<1024,2048>(bank,input,gains,expert%128,index/8,col);
        if(t%16==0) pair[j]=value;
    }
    __syncthreads();
    gated_group(f(pair[t%128]),f(pair[t%128+128]),x,scales,inverse[index]*4+blockIdx.x);
}

template<int N,int K,bool Broadcast=false,bool Owned=false>
__global__ void cached_mv(Expert bank,const int* ids,const int* inverse,
                          const I* x,const float* xs,B* y,int pitch,int rank=0) {
    int r=inverse[blockIdx.y], expert=ids[blockIdx.y];
    if constexpr(Owned) {
        if(expert/128!=rank) return;
        expert%=128;
    }
    int lane=threadIdx.x%16,col=blockIdx.x*8+threadIdx.x/16;
    // Gate and Up see one common input for all eight routes. Down sees
    // eight distinct activations in expert-sorted order.
    int input=Broadcast?int(blockIdx.y)/8:r;
    B value=cached_value<N,K>(bank,x,xs,expert,input,col);
    if(!lane) y[r*pitch+col]=value;
}

template<int N>
__global__ void join_rows(B* dst,const B* second) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    reinterpret_cast<Vec*>(dst)[(i/(N/8)*2+1)*(N/8)+i%(N/8)]=reinterpret_cast<const Vec*>(second)[i];
}

template<int N,int K>
inline B* parallel_experts(Math& op,Peer& peer,Expert here,Expert there,int rows,
                             int* ids,int* inverse,int* ends,Tile* tiles,I* x,float* xs,B* y) {
    auto incoming=op.scratch.take<B>(size_t(rows)*N);
    auto begin=reinterpret_cast<U*>(ids);
    int inputs=(K==2048 && !tiles)?rows/8:rows;
    size_t bytes=reinterpret_cast<U*>(x+inputs*K)-begin;
    require(bytes<=peer.capacity,"TP2 packet overflow");
    auto& worker=*peer.worker;
    auto mirror=[&](auto p) {
        auto delta=reinterpret_cast<U*>(p)-begin;
        return reinterpret_cast<decltype(p)>(static_cast<U*>(worker.packet.ptr)+delta);
    };
    auto project=[&](Expert bank,B* dest,hipStream_t stream,bool remote) {
        auto map=[&](auto ptr) {return remote?mirror(ptr):ptr;};
        int pitch=remote?N:2*N;
        if(!tiles) {
            cached_mv<N,K,K==2048><<<dim3(N/8,rows),128,0,stream>>>(bank,map(ids),map(inverse),
                                                           map(x),map(xs),dest,pitch);
        } else if(!bank.cache) {
            require(bank.codes && bank.book,"missing packed expert bank");
            tile_mm<N,K,false>(stream,map(ends),map(tiles),rows,bank,map(x),map(xs),dest,pitch);
        } else {
            tile_mm<N,K,true>(stream,map(ends),map(tiles),rows,bank,map(x),map(xs),dest,pitch);
        }
        check(hipGetLastError());
    };
    peer.issue(op.s,{begin,worker.output,incoming,bytes,rows*N*sizeof(B)},
               [&](hipStream_t s){project(there,worker.output,s,true);});
    project(here,y,op.s,false);
    return incoming;
}
template<int N>
inline void collect_experts(Math& op,Peer& peer,int rows,B* y,const B* incoming) {
    peer.join(op.s);
    join_rows<N><<<rows*N/(8*128),128,0,op.s>>>(y,incoming);
}
template<int N,int K>
inline void prompt_mm(Math& op,const int* ends,const Tile* tiles,int rows,Expert bank,
                      const I* x,const float* xs,B* y,const int* tokens=nullptr) {
    if(op.temp_weights && rows>=8*256) {
        bank.cache=op.temp_weights;
        materialize<<<dim3(N*K/8/256,256),256,0,op.s>>>(bank.codes,bank.book,bank.cache,K,ends);
        tile_mm<N,K,true>(op.s,ends,tiles,rows,bank,x,xs,y,N,0,0,tokens);
    } else {
        tile_mm<N,K,false>(op.s,ends,tiles,rows,bank,x,xs,y,N,0,0,tokens);
    }
}

// The worker receives one quantized input per token and all routing metadata.
// Every routed expert, including Down, runs entirely on its owner. The ordered
// top-8 sum is kept on rank 0 to avoid changing FP32 reduction order.
__global__ void route_tokens(const int* inverse,int* tokens) {
    int i=blockIdx.x*8+threadIdx.x;
    tokens[inverse[i]]=blockIdx.x;
}
// Eight target rows contain 64 choices and at most eight uses of a
// given expert. Build the exact permutation, expert bounds, token map and
// compact list of occupied WMMA tiles together on the ready-event path.
__global__ void window_tiles(const int* ids,int* ends,int* inverse,Tile* tiles,int* tokens) {
    __shared__ unsigned mask[2][256];
    __shared__ int base[256],totals[8];
    int e=threadIdx.x,lane=e%32,wave=e/32;
    mask[0][e]=mask[1][e]=0;
    __syncthreads();
    if(e<64) atomicOr(&mask[wave][ids[e]],1u<<lane);
    __syncthreads();
    int count=__popc(mask[0][e])+__popc(mask[1][e]);
    // Pack two independent inclusive scans. Both sums fit in eight bits.
    int prefix=count+((count!=0)<<8);
#pragma unroll
    for(int d=1;d<32;d*=2) {
        int prev=__shfl_up(prefix,d,32);
        if(lane>=d) prefix+=prev;
    }
    if(lane==31) totals[wave]=prefix;
    __syncthreads();
    for(int w=0;w<wave;w++) prefix+=totals[w];
    ends[e]=prefix&255;
    base[e]=(prefix&255)-count;
    if(count) tiles[prefix>>8]={e,base[e]};
    if(e==255) tiles[0]={prefix>>8,0};
    __syncthreads();
    if(e<64) {
        int id=ids[e];
        int row=base[id]+__popc(mask[wave][id]&((1u<<lane)-1));
        if(wave) row+=__popc(mask[0][id]);
        inverse[e]=row;
        tokens[row]=e/8;
    }
}

// Inactive expert rows never need clearing, activation or quantization.
// Their owner alone consumes the sorted pair written by the WMMA grid.
__global__ void window_gate(const B* pair,const int* ids,const int* inverse,I* x,float* scales,int rank) {
    int route=blockIdx.y;
    if(ids[route]/128!=rank) return;
    int row=inverse[route],c=row*1024+blockIdx.x*128+threadIdx.x;
    gated_group(f(pair[c]),f(pair[c+512]),x,scales,row*4+blockIdx.x);
}
struct Protected {
    unsigned mask[8]{};
    __device__ bool contains(int id) const {return mask[id/32]&(1u<<(id%32));}
};

// One workgroup computes a contiguous 128-byte part of a returned Down
// row. Gather the 16-lane dot products in LDS before writing across PCIe.
// The remote projection never materializes a second full output matrix.
__global__ void send_down(Expert bank,const int* ids,const int* inverse,
                          const I* activated,const float* gains,B* dst,Protected fallback,
                          unsigned long long* sent) {
    int route=blockIdx.y,e=ids[route];
    if(e<128 || fallback.contains(e)) return;
    int row=inverse[route],t=threadIdx.x,base=blockIdx.x*64;
    __shared__ B packet[64];
#pragma unroll
    for(int j=0;j<4;j++) {
        int col=j*16+t/16;
        B value=cached_value<2048,512>(bank,activated,gains,e-128,row,base+col);
        if(!(t%16)) packet[col]=value;
    }
    __syncthreads();
    if(t<64) dst[row*2048+base+t]=packet[t];
    if(!base && !t) atomicAdd(sent,1ull);
}

__global__ void tiled_down(Expert bank,const int* ids,const int* inverse,
                           const I* activated,const float* gains,B* dst,int rank,
                           Protected fallback,unsigned long long* sent) {
    int route=blockIdx.y,e=ids[route],t=threadIdx.x;
    if(e/128!=rank || (sent && fallback.contains(e))) return;
    int row=inverse[route],base=blockIdx.x*256+(t&~15);
    B result=expert_columns<2048,512>(bank,activated,gains,e%128,row,base);
    dst[row*2048+base+rcptc_device::red16_row(t)]=result;
    if(sent && !blockIdx.x && !t) atomicAdd(sent,1ull);
}

// Each 16-lane group owns a matching Gate/Up pair. Two accumulators
// share all 16 activation fragments and scale products. Compared with
// owned_gate the 64-route window has 16 times as many workgroups. Stage
// the BF16 pair only for live rows, then apply the exact grouped FWHT.
__global__ void window_pair(Expert bank,const int* ids,const int* inverse,const I* x,
                            const float* xs,B* pair,int rank) {
    int r=blockIdx.y,e=ids[r];
    if(e/128!=rank) return;
    e%=128;
    int lane=threadIdx.x%16,col=blockIdx.x*8+threadIdx.x/16;
    using rcptc_device::i2v;
    auto w=reinterpret_cast<const i2v*>(bank.cache+(e*1024+col)*2048);
    auto a=reinterpret_cast<const i2v*>(x+(r/8)*2048);
    auto scales=bank.scales+e*(1024+16);
    float sums[2]{};
#pragma unroll 4
    for(int g=0;g<16;g++) {
        int i=g*16+lane;
        auto input=a[i];
        float scale=xs[(r/8)*16+g]*scales[1024+g];
#pragma unroll
        for(int j=0;j<2;j++) {
            auto q=w[j*512*256+i];
            int dot=__builtin_amdgcn_sudot4(true,q[0],true,input[0],0,false);
            dot=__builtin_amdgcn_sudot4(true,q[1],true,input[1],dot,false);
            dot=row_add<8>(row_add<4>(row_add<2>(row_add<1>(dot))));
            sums[j]+=dot*scale;
        }
    }
    if(!lane) for(int j=0;j<2;j++)
        pair[inverse[r]*1024+col+j*512]=b(sums[j]*scales[col+j*512]);
}

// Eight verifier positions issue 64 routes. Four lanes cover one channel
// pair, sharing two aligned 16-byte activation loads per quantization group.
// Only integer dots are reassociated. Scaled groups accumulate in K order.
using Bytes16=int __attribute__((ext_vector_type(4)));
__device__ inline int packed_dot(Bytes16 w,Bytes16 x,int sum=0) {
#pragma unroll
    for(int i=0;i<4;i++) sum=__builtin_amdgcn_sudot4(true,w[i],true,x[i],sum,false);
    return sum;
}
__global__ void vector_gate8(Expert bank,const int* ids,const int* inverse,
                             const I* input,const float* gains,I* x,float* scales,int rank) {
    int r=blockIdx.y,e=ids[r],t=threadIdx.x;
    if(e/128!=rank) return;
    e%=128;
    int lane=t%4,c=blockIdx.x*128+t/4;
    auto a=reinterpret_cast<const Bytes16*>(input+(r/8)*2048);
    auto w=reinterpret_cast<const Bytes16*>(bank.cache+(e*1024+c)*2048);
    auto s=bank.scales+e*1040;
    float sum[2]{};
#pragma unroll 2
    for(int g=0;g<16;g++) {
        int i=g*8+lane;
        auto u=a[i],v=a[i+4];
        float gain=gains[(r/8)*16+g]*s[1024+g];
#pragma unroll
        for(int j=0;j<2;j++) {
            auto row=w+j*512*128;
            int p=packed_dot(row[i+4],v,packed_dot(row[i],u));
            p+=__shfl_xor(p,2,4);
            p+=__shfl_xor(p,1,4);
            sum[j]+=p*gain;
        }
    }
    __shared__ B pair[256];
    if(!lane) {
        pair[t/4]=b(sum[0]*s[c]);
        pair[t/4+128]=b(sum[1]*s[c+512]);
    }
    __syncthreads();
    gated_group(f(pair[t%128]),f(pair[t%128+128]),x,scales,inverse[r]*4+blockIdx.x);
}

__global__ void vector_down8(Expert bank,const int* ids,const int* inverse,
                             const I* x,const float* gains,B* out,int rank,
                             Protected fallback,unsigned long long* sent) {
    int route=blockIdx.y,e=ids[route],t=threadIdx.x;
    if(e/128!=rank || (sent && fallback.contains(e))) return;
    int r=inverse[route],col=blockIdx.x*32+t/8;
    auto w=reinterpret_cast<const Bytes16*>(bank.cache+(e%128*2048+col)*512);
    auto a=reinterpret_cast<const Bytes16*>(x+r*512);
    auto s=bank.scales+e%128*2052;
    float sum=0;
#pragma unroll
    for(int g=0;g<4;g++) {
        int i=g*8+t%8;
        int p=packed_dot(w[i],a[i]);
#pragma unroll
        for(int d=4;d;d/=2) p+=__shfl_xor(p,d,8);
        sum+=p*(gains[r*4+g]*s[2048+g]);
    }
    if(t%8==0) out[r*2048+col]=b(sum*s[col]);
    if(sent && !blockIdx.x && !t) atomicAdd(sent,1ull);
}

inline void owner_pipeline(hipStream_t s,Arena& scratch,int rank,Expert gu,Expert down,
                           int rows,const int* ids,const int* inverse,const int* ends,
                           const Tile* tiles,const int* tokens,const I* input,
                           const float* scales,B* output,bool fuse,bool tiled,bool paired,bool vector8,bool down8,bool panel,bool panel_down,
                           unsigned long long* send=nullptr,Protected fallback={}) {
    Mark reset(scratch);
    auto pair=scratch.take<B>(rows*1024);
    auto activated=scratch.take<I>(rows*512);
    auto gain=scratch.take<float>(rows*4);
    bool vectorized=vector8 && !tiles && rows==64;
    if(panel_down && tiles && rows==64) {
        // Group only the Down projection. The fused gate writes activated
        // rows in exactly the permutation consumed by its WMMA panels.
        owned_gate<<<dim3(4,rows),256,0,s>>>(gu,ids,inverse,input,scales,activated,gain,rank);
    } else if(vectorized) {
        vector_gate8<<<dim3(4,rows),512,0,s>>>(gu,ids,inverse,input,scales,activated,gain,rank);
    } else if(tiles && rows==64) {
        if(panel)
            panel8<1024,2048><<<dim3(16,rows),128,0,s>>>(ends,tiles,gu,input,scales,pair,rank,tokens);
        else
            tile_mm<1024,2048,true,true>(s,ends,tiles,rows,gu,input,scales,pair,1024,0,rank,tokens);
        window_gate<<<dim3(4,rows),128,0,s>>>(pair,ids,inverse,activated,gain,rank);
    } else if(paired && rows==64 && !tiles) {
        window_pair<<<dim3(64,rows),128,0,s>>>(gu,ids,inverse,input,scales,pair,rank);
        window_gate<<<dim3(4,rows),128,0,s>>>(pair,ids,inverse,activated,gain,rank);
    } else if(tiled && !tiles) {
        tiled_gate<<<dim3(4,rows),256,0,s>>>(gu,ids,inverse,input,scales,activated,gain,rank);
    } else if(fuse && !tiles) {
        owned_gate<<<dim3(4,rows),256,0,s>>>(gu,ids,inverse,input,scales,activated,gain,rank);
    } else {
        // Inactive rows have no producer on this rank. Their Down projections
        // are skipped and the merge never reads them.
        check(hipMemsetAsync(pair,0,rows*1024*sizeof(B),s));
        if(tiles)
            tile_mm<1024,2048,true,true>(s,ends,tiles,rows,gu,input,scales,pair,1024,0,rank,tokens);
        else
            cached_mv<1024,2048,true,true><<<dim3(128,rows),128,0,s>>>(gu,ids,inverse,input,scales,pair,1024,rank);
        check(rcptc_transform(pair,activated,gain,rows,512,true,s));
    }
    if(down8 && !tiles && rows==64)
        vector_down8<<<dim3(64,rows),256,0,s>>>(down,ids,inverse,activated,gain,output,rank,fallback,send);
    else if(tiles && rows==64 && panel)
        panel8<2048,512><<<dim3(32,rows),128,0,s>>>(ends,tiles,down,activated,gain,output,rank,nullptr);
    else if(tiles)
        tile_mm<2048,512,true,true>(s,ends,tiles,rows,down,activated,gain,output,2048,0,rank);
    else if(tiled)
        tiled_down<<<dim3(8,rows),256,0,s>>>(down,ids,inverse,activated,gain,output,rank,fallback,send);
    else if(send)
        send_down<<<dim3(32,rows),256,0,s>>>(down,ids,inverse,activated,gain,output,fallback,send);
    else
        cached_mv<2048,512,false,true><<<dim3(256,rows),128,0,s>>>(down,ids,inverse,activated,gain,output,2048,rank);
    check(hipGetLastError());
}

// Read the peer reply in its wire layout and update all four HC lanes.
// Split Down returns only the upper 1024 columns. Protected rows always
// contain a complete local BF16 result after the fallback projections.
template<bool Split>
__device__ inline void merge_channel(const B* local,const B* remote,const int* ids,const int* inverse,
                              const float* gates,B shared,const B* gate,float* output,
                              Protected fallback,B* h,const B* injection,int i) {
    int row=i/2048;
    float sum=0;
    for(int j=row*8;j<row*8+8;j++) {
        int e=ids[j];
        int col=i%2048,sorted=inverse[j];
        bool other=remote && (Split?col>=1024:e>=128) && !fallback.contains(e);
        B value=other?remote[sorted*(Split?1024:2048)+col%(Split?1024:2048)]
                     :local[sorted*2048+col];
        sum+=gates[j]*f(value);
    }
    float v=sum+f(shared)*sigmoid(f(gate[row]));
    if(h) {
        for(int j=0;j<4;j++) {
            int idx=row*8192+j*2048+i%2048;
            h[idx]=b(f(h[idx])+2*sigmoid(roundb(f(injection[row*4+j])/4))*v);
        }
    } else output[i]=v;
}

template<bool Split>
__global__ void combine_owned(const B* local,const B* remote,const int* ids,const int* inverse,
                              const float* gates,const B* shared,const B* gate,float* output,
                              Protected fallback,B* h,const B* injection) {
    int i=blockIdx.x*256+threadIdx.x;
    merge_channel<Split>(local,remote,ids,inverse,gates,shared[i],gate,output,fallback,h,injection,i);
}

// The shared Gate and Up rows use the same activation. Preserve both
// BF16 rounding boundaries of gated() without publishing the pair.
template<int Rows>
__global__ void shared_expand(const B* x,Matrix gu,Matrix scalar,B* activated,B* gate) {
    int wave=threadIdx.x/32;
    if(blockIdx.x==128) {
        if(!wave) dot_rows<Rows>(x,scalar,gate,0,0);
    } else dot_pair<Rows,2048,true>(x,gu,activated,blockIdx.x*4+wave);
}

// Each wave computes one shared Down channel. Its rounded output feeds
// the original ordered top-8 reduction directly, with optional HC injection.
template<int Rows>
__global__ void shared_merge(const B* x,Matrix down,const B* local,const B* remote,
                             const int* ids,const int* inverse,const float* gates,const B* gate,
                             float* output,Protected fallback,B* h,const B* injection) {
    int col=blockIdx.x*8+threadIdx.x/32,lane=threadIdx.x%32;
    float sums[Rows]{};
#pragma unroll
    for(int i=8*lane;i<512;i+=256) {
        Vec w=*reinterpret_cast<const Vec*>(down.data+col*512+i);
#pragma unroll
        for(int r=0;r<Rows;r++) {
            Vec v=*reinterpret_cast<const Vec*>(x+r*512+i);
#pragma unroll
            for(int j=0;j<8;j++) sums[r]=fmaf(f(v[j]),f(w[j]),sums[r]);
        }
    }
    __shared__ B values[Rows*8];
#pragma unroll
    for(int r=0;r<Rows;r++) {
        B value=b(wave_sum(sums[r]));
        if(!lane) values[r*8+threadIdx.x/32]=value;
    }
    __syncthreads();
    if(threadIdx.x<Rows*8) {
        int index=threadIdx.x/8*2048+blockIdx.x*8+threadIdx.x%8;
        merge_channel<false>(local,remote,ids,inverse,gates,values[threadIdx.x],gate,
                             output,fallback,h,injection,index);
    }
}

// The destination retains its sorted row numbers, but only live remote
// rows cross the link. Unwritten slots are never read by combine_owned.
// The decision is made again on every replay, including mixed protection.
__global__ void return_experts(const int* ids,const int* inverse,Protected fallback,
                               const B* src,B* dst,unsigned long long* sent) {
    int route=blockIdx.x,e=ids[route];
    if(e<128 || fallback.contains(e)) return;
    int i=inverse[route]*256+threadIdx.x;
    reinterpret_cast<Vec*>(dst)[i]=reinterpret_cast<const Vec*>(src)[i];
    if(!threadIdx.x) atomicAdd(sent,1ull);
}

// Publish real fields, not arena padding. The producer event is recorded
// after this kernel; rank 1 may consume its packet immediately after wait.
__global__ void publish_inputs(const B* src,I* local,float* scales,const int* ids,
                               const int* inverse,const int* ends,int rows,U* packet) {
    int group=blockIdx.x,t=threadIdx.x,i=group*128+t;
    auto begin=reinterpret_cast<const U*>(ids);
    auto other=reinterpret_cast<I*>(packet+(reinterpret_cast<const U*>(local)-begin));
    auto gains=reinterpret_cast<float*>(packet+(reinterpret_cast<const U*>(scales)-begin));
    if(i<rows) {
        reinterpret_cast<int*>(packet)[i]=ids[i];
        reinterpret_cast<int*>(packet+(reinterpret_cast<const U*>(inverse)-begin))[i]=inverse[i];
    }
    if(ends && i<256)
        reinterpret_cast<int*>(packet+(reinterpret_cast<const U*>(ends)-begin))[i]=ends[i];
    __shared__ float temp[128];
    float a=fwht<128>(f(src[i]),temp);
    float scale=reduce<true>(fabsf(a))/127.f;
    I byte=scale>0?I(fminf(127.f,fmaxf(-127.f,nearbyintf(a/scale)))):0;
    if(!t) gains[group]=scales[group]=scale;
    other[i]=local[i]=byte;
}

// Diagnostic run only. Count actual active routes on each device per
// eight-row dispatch. Plain overrides are always computed on rank 0.
__global__ void route_load(const int* ids,Protected fallback,unsigned long long* totals,bool parity=false) {
    int t=threadIdx.x,e=ids[t];
    bool remote=(parity?(e&1):e>=128) && !fallback.contains(e);
    unsigned n=unsigned(reduce(remote?1.f:0.f));
    if(!t) {
        atomicAdd(totals,1ull);
        atomicAdd(totals+1,static_cast<unsigned long long>(n));
        atomicAdd(totals+2,static_cast<unsigned long long>(abs(64-int(n)*2)));
    }
}

inline B* dispatch_owned(Math& op,Peer& peer,const Layer& l,int rows,int* ids,int* inverse,
                         int* ends,Tile* tiles,int* tokens,I* a,float* scales,B* result,const B* publish) {
    auto remote=op.scratch.take<B>(rows*2048);
    auto begin=reinterpret_cast<U*>(ids);
    size_t bytes=reinterpret_cast<U*>(a+(rows/8)*2048)-begin;
    require(bytes<=peer.capacity,"expert owner packet overflow");
    auto& worker=*peer.worker;
    auto mirror=[&](auto ptr) {
        if(!ptr) return ptr;
        auto offset=reinterpret_cast<U*>(ptr)-begin;
        return reinterpret_cast<decltype(ptr)>(static_cast<U*>(worker.packet.ptr)+offset);
    };
    // With sparse replies the remote graph itself writes rank 0's
    // scratch. Suppress the usual full-buffer copy on both transports.
    size_t reply=peer.sparse?0:rows*2048*sizeof(B);
    if(publish) {
        publish_inputs<<<rows*2,128,0,op.s>>>(publish,a,scales,ids,inverse,ends,rows,static_cast<U*>(worker.packet.ptr));
        bytes=rows*(2*sizeof(int)+2*sizeof(float)+256)+(ends?256*sizeof(int):0);
    }
    if(rows==64 && op.strict && peer.balance.ptr) {
        Protected mask;
        for(int e:l.protected_ids) mask.mask[e/32]|=1u<<(e%32);
        route_load<<<1,64,0,op.s>>>(ids,mask,static_cast<unsigned long long*>(peer.balance.ptr));
    }
    peer.issue(op.s,{begin,worker.output,remote,bytes,reply,false,publish!=nullptr},[&](hipStream_t s) {
        Protected fallback;
        for(int e:l.protected_ids) fallback.mask[e/32]|=1u<<(e%32);
        bool direct=peer.down_send && !tiles;
        owner_pipeline(s,worker.staging,1,l.gu_peer,l.down_peer,rows,mirror(ids),mirror(inverse),
                       mirror(ends),mirror(tiles),mirror(tokens),mirror(a),mirror(scales),
                       direct?remote:worker.output,peer.fuse,peer.expert_tile,peer.pair8 && op.strict,peer.vector8 && op.strict,peer.down8 && op.strict,peer.panel && op.strict,peer.panel_down && op.strict,
                       direct?worker.returned_rows:nullptr,fallback);
        if(peer.sparse && !direct) {
            return_experts<<<rows,256,0,s>>>(mirror(ids),mirror(inverse),fallback,
                                             worker.output,remote,worker.returned_rows);
            check(hipGetLastError());
        }
    });
    owner_pipeline(op.s,op.scratch,0,l.gu,l.down,rows,ids,inverse,ends,tiles,tokens,a,scales,result,peer.fuse,
                   peer.expert_tile,peer.pair8 && op.strict,peer.vector8 && op.strict,peer.down8 && op.strict,peer.panel && op.strict,peer.panel_down && op.strict);
    return remote;
}

inline void moe(Math& op,const Layer& l,const B* x,float* y,int m,Peer* peer=nullptr,
                B* h=nullptr,const B* injection=nullptr,const PleProjection* next_ple=nullptr,
                unsigned long long* alternatives=nullptr,int trunk=0) {
    if(l.local_experts) peer=nullptr;
    auto& buf=op.scratch;
    Mark mark(buf);
    auto s=op.s;
    int rows=m*8;
    auto ids=buf.take<int>(rows);
    auto inverse=buf.take<int>(rows);
    // Only the WMMA path consumes tile metadata on the peer. Place ends
    // outside the small packet and size the reused buffers for the larger
    // of one 2048-wide token and its eight 512-wide routed activations.
    bool owned=peer && peer->owned;
    bool compact=peer && !owned && !peer->packed_down && (rows<=32 || (m==8 && peer->wide && op.strict)) &&
                 (m==1 || !peer->verify_tiles);
    // Small owner GEMVs use the original route order and need no bins.
    // Protected layers still need sorted ranges for the BF16 overrides.
    bool group=owned && (peer->reuse8 || peer->panel) && m==8 && op.strict;
    bool direct=owned && !group && peer->route_fuse && m<=8 && l.protected_ids.empty();
    int* ends=(compact || direct)?nullptr:buf.take<int>(256);
    Tile* tiles=(compact || (owned && !group && m<=8))?nullptr:buf.take<Tile>(1+tile_capacity(rows));
    const bool reuse=op.registry.gu(!peer,m);
    auto tokens=(owned || reuse) && tiles?buf.take<int>(rows):nullptr;
    int width=compact?512:2048;
    // GU reads one activation per token. Down still writes eight 512-wide
    // activations per token into the same storage after GU has finished.
    int inputs=owned?m:reuse?2*m:rows;
    auto scales=buf.take<float>(inputs*(width/128));
    auto a=buf.take<I>(inputs*width);
    if(compact) ends=buf.take<int>(256);
    auto gates=buf.take<float>(rows);
    // Only routed WMMA tiles use the outer width. Changing the M dimension
    // of a rocBLAS router or shared projection can change its reduction
    // tree and the selected experts, even for identical input tokens.
    auto project=[&](const B* input,Matrix w) {
        if(!trunk || trunk>=m) return op.proj(input,w,m);
        auto output=buf.take<B>(size_t(m)*w.n);
        for(int base=0;base<m;base+=trunk)
            op.linear(input+base*w.k,w,output+base*w.n,std::min(m-base,trunk));
        return output;
    };
    auto logits=project(x,l.get("ffn_gate_inp"));
    route<<<m,256,0,s>>>(logits,ids,gates,direct?inverse:nullptr,owned && l.striped_experts);
    if(alternatives && m==8 && op.strict) {
        Protected mask;
        for(int e:l.protected_ids) mask.mask[e/32]|=1u<<(e%32);
        // The diagnostic runner only admits TP1. Both distributions
        // therefore see the same original IDs and the same overrides.
        route_load<<<1,64,0,s>>>(ids,mask,alternatives);
        route_load<<<1,64,0,s>>>(ids,mask,alternatives+3,true);
    }
    if(group) window_tiles<<<1,256,0,s>>>(ids,ends,inverse,tiles,tokens);
    else {
        if(!direct) bin_routes<<<1,256,0,s>>>(ids,ends,inverse,rows);
        if((m>1 || peer) && tiles) pack_tiles<<<1,256,0,s>>>(ends,tiles);
        if(tokens) route_tokens<<<m,8,0,s>>>(inverse,tokens);
    }
    auto src=reuse?nullptr:buf.take<B>(rows*2048);
    auto gu=buf.take<B>(rows*1024);
    auto result=buf.take<B>(rows*2048);
    auto tmp=buf.take<B>(rows*512);
    // Only the owner path has disjoint local/remote Down buffers. Its
    // protected rows use the original x and never read the peer reply.
    bool overlap=owned && peer->late_join && !l.protected_ids.empty();
    if(src && !overlap && ((!compact && !owned) || !l.protected_ids.empty()))
        distribute<<<rows,256,0,s>>>(x,inverse,src);
    bool publish=owned && peer->push_inputs && !tiles && m<=8;
    if(!publish) check(rcptc_transform((compact || owned || reuse)?x:src,a,scales,(compact || owned || reuse)?m:rows,2048,false,s));
    B* second=nullptr;
    if(owned) {
        second=dispatch_owned(op,*peer,l,rows,ids,inverse,ends,tiles,tokens,a,scales,result,publish?x:nullptr);
    } else if(peer) {
        Mark packet(buf);
        auto second=parallel_experts<512,2048>(op,*peer,l.gu,l.gu_peer,rows,ids,inverse,ends,tiles,a,scales,gu);
        if(peer->fuse) {
            peer->join(s);
            join_gate<<<rows*4,128,0,s>>>(gu,second,a,scales);
        } else collect_experts<512>(op,*peer,rows,gu,second);
    } else if(m==1) expert_mv<1024,2048><<<dim3(128,rows),128,0,s>>>(l.gu,ids,inverse,a,scales,gu,reuse);
    else prompt_mm<1024,2048>(op,ends,tiles,rows,l.gu,a,scales,gu,tokens);
    if(!owned) {
        if(!peer || !peer->fuse) check(rcptc_transform(gu,a,scales,rows,512,true,s));
        if(peer) second=parallel_experts<1024,512>(op,*peer,l.down,l.down_peer,rows,ids,inverse,ends,tiles,a,scales,result);
        else if(m==1) expert_mv<2048,512><<<dim3(256,rows),128,0,s>>>(l.down,ids,inverse,a,scales,result);
        else if(op.registry.registers(!peer,m,op.strict))
            expert_tiles<2048,512,false,false,true><<<dim3(32,tile_capacity(rows)),128,0,s>>>(
                ends,tiles,l.down,a,scales,result,2048,0,0,nullptr);
        else prompt_mm<2048,512>(op,ends,tiles,rows,l.down,a,scales,result);
    }
    // The shared branch reads x only. Run it while the peer finishes Down,
    // then join before any protected rows are overwritten. The packet stays
    // live in the scratch arena through the wait.
    auto gu_shared=l.get("ffn_gate_up_shexp"),down_shared=l.get("ffn_down_shexp");
    auto scalar=l.get("ffn_gate_shexp");
    bool fused=op.shared_fuse && (!peer || owned) && op.short_projection(m) &&
               !gu_shared.packed && !down_shared.packed && !scalar.packed;
    B *shared,*gate;
    if(fused) {
        // tmp is reused by protected experts before the final merge.
        shared=buf.take<B>(m*512);
        gate=buf.take<B>(m);
        short_rows(m,[&](auto size) {
            shared_expand<decltype(size)::value><<<129,128,0,s>>>(x,gu_shared,scalar,shared,gate);
        });
    } else {
        auto pair=project(x,gu_shared);
        gated<<<dim3(2,m),256,0,s>>>(pair,tmp,nullptr,0);
        shared=project(tmp,down_shared);
        gate=project(x,scalar);
    }
    // Layer 1 PLE projections read only the immutable token features.
    // Issue on rank 0 while the layer 0 expert packet is still in flight.
    // The PLE gate, state and HC residual consume the joined value later.
    if(next_ple) next_ple->project(op,m);
    if(overlap) distribute<<<rows,256,0,s>>>(x,inverse,src);
    else if(peer && (owned || h)) peer->join(s);
    else if(peer) collect_experts<1024>(op,*peer,rows,result,second);
    // One route per expert per token at most. Empty protected runs exit on
    // the device. The unquantized branch must use the original BF16 input.
    for(int e:l.protected_ids) {
        auto name=std::to_string(e);
        protected_mv<<<dim3(128,m),256,0,s>>>(reuse?x:src,l.get("p"+name),gu,ends,e,reuse?tokens:nullptr);
        gated<<<dim3(2,m),256,0,s>>>(gu,tmp,ends,e);
        protected_mv<<<dim3(256,m),256,0,s>>>(tmp,l.get("d"+name),result,ends,e);
    }
    if(overlap) peer->join(s);
    if(owned || h || fused) {
        Protected fallback;
        for(int e:l.protected_ids) fallback.mask[e/32]|=1u<<(e%32);
        if(fused) {
            short_rows(m,[&](auto size) {
                shared_merge<decltype(size)::value><<<256,256,0,s>>>(shared,down_shared,result,second,
                    ids,inverse,gates,gate,y,fallback,h,injection);
            });
        } else if(owned) combine_owned<false><<<m*8,256,0,s>>>(result,second,ids,inverse,gates,shared,gate,y,fallback,h,injection);
        else combine_owned<true><<<m*8,256,0,s>>>(result,second,ids,inverse,gates,shared,gate,y,fallback,h,injection);
    } else combine_experts<<<m*8,256,0,s>>>(result,inverse,gates,shared,gate,y);
}
}
