// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "../hip/cptc_register.cuh"
#include "runtime.hpp"

namespace direct {
// One entry per *occupied* 16-row WMMA tile. The bound follows from
// sum(ceil(count[e]/16)) <= floor((rows + 15*256)/16).
struct Tile { int expert, start; };
inline int tile_capacity(int rows) {return std::min(rows,(rows+15*256)/16);}
__global__ void pack_tiles(const int* ends,Tile* tiles) {
    __shared__ int count;
    int e=threadIdx.x;
    if(!e) count=0;
    __syncthreads();
    int begin=e?ends[e-1]:0;
    int n=(ends[e]-begin+15)/16;
    if(n) {
        int at=atomicAdd(&count,n);
        for(int j=0;j<n;j++) tiles[1+at+j]={e,begin+j*16};
    }
    __syncthreads();
    if(!e) tiles[0]={count,0};
}

__device__ inline rcptc_device::i2v expand_word(const unsigned* codes,const I* book,
                                                int col,int k,int offset) {
    unsigned w[4];
#pragma unroll
    for(int i=0;i<4;i++) w[i]=codes[((col&~127)|((col-i)&127))*(k/8)+offset];
    rcptc_device::i2v a{};
#pragma unroll
    for(int i=0;i<8;i++) {
        unsigned state=((w[0]>>(i*4))&15) | (((w[1]>>(i*4))&15)<<4) |
                       (((w[2]>>(i*4))&15)<<8) | (((w[3]>>(i*4))&15)<<12);
        a[i/4]|=int(unsigned(U(book[state]))<<(8*(i%4)));
    }
    return a;
}

// With room on two cards, expand each resident shard once to an INT8
// execution cache. No requantization: the signed bytes are exact LUT results.
__global__ void materialize(const unsigned* codes,const I* book,I* cache,int k,const int* ends=nullptr) {
    int e=blockIdx.y;
    if(ends && ends[e]==(e?ends[e-1]:0)) return;
    int idx=(blockIdx.x+e*gridDim.x)*256+threadIdx.x;
    int col=idx/(k/8),offset=idx%(k/8);
    reinterpret_cast<rcptc_device::i2v*>(cache)[idx]=expand_word(codes,book,col,k,offset);
}
// Direct stores eight column nibbles per word, unlike the offline
// pre-transposed projection format. Pair states i and i+4 before bit
// reversal so both halves enter the existing vector CPTC index function.
__device__ inline rcptc_device::i2v register_down(const unsigned* codes,int col,int offset) {
    unsigned w[4];
#pragma unroll
    for(int j=0;j<4;j++) w[j]=codes[((col&~127)|((col-j)&127))*64+offset];
    unsigned lo=0,hi=0;
#pragma unroll
    for(int i=0;i<4;i++) {
        unsigned pair=0;
#pragma unroll
        for(int j=0;j<4;j++) pair|=((w[j]>>(i*4))&0x000f000fu)<<(4*j);
        auto index=rcptc_device::indices(__builtin_bitreverse32(pair));
        lo|=unsigned(index[1])<<(i*8);
        hi|=unsigned(index[0])<<(i*8);
    }
    return {int(rcptc_device::reg4(lo)),int(rcptc_device::reg4(hi))};
}

template<int N,int K,bool Cached,bool Owned=false,bool Registers=false>
__global__ void expert_tiles(const int* ends,const Tile* tiles,Expert bank,
                              const I* x,const float* xs,B* y,int pitch,int offset,int rank,const int* tokens) {
    using namespace rcptc_device;
    if(int(blockIdx.y)>=tiles[0].expert) return;
    Tile tile=tiles[1+blockIdx.y];
    int e=tile.expert,lane=threadIdx.x%32;
    int col=blockIdx.x*64+threadIdx.x/32*16;
    int row=tile.start+int(frag_c(lane)),input=min(row,ends[e]-1);
    if constexpr(Owned) {
        if(e/128!=rank) return;
        e%=128;
    }
    if(tokens) input=tokens[input];
    auto scales=bank.scales+e*(N+K/128);
    f8v acc{};
    for(int g=0;g<K/128;g++) {
        f8v raw{};
#pragma unroll
        for(int i=0;i<8;i++) {
            int word=g*16+i*2+lane/16;
            i2v weights;
            if constexpr(Registers) {
                static_assert(K==512 && !Cached && !Owned);
                weights=register_down(bank.codes+size_t(e)*N*K/8,col+frag_c(lane),word);
            } else if constexpr(Cached) {
                weights=reinterpret_cast<const i2v*>(bank.cache)[((e*N+col+frag_c(lane))*(K/8))+word];
            } else {
                weights=expand_word(bank.codes+size_t(e)*N*K/8,bank.book,col+frag_c(lane),K,word);
            }
            auto a=reinterpret_cast<const i2v*>(x)[input*(K/8)+word];
            raw=mma_i8(weights,a,raw);
        }
        float scale=xs[input*(K/128)+g]*scales[N+g];
        auto ints=__builtin_bit_cast(i8v,raw);
#pragma unroll
        for(int i=0;i<8;i++) acc[i]+=ints[i]*scale;
    }
    if(row<ends[tile.expert]) for(int j=0;j<8;j++) {
        int c=col+acc_row(lane,j);
        y[row*pitch+offset+c]=b(acc[j]*scales[c]);
    }
}

// One wave stages a 16-output by 128-K panel. Each group of eight lanes
// reads a full contiguous 128-byte line. Padding breaks the stride when
// reading the two K halves back in RDNA4 WMMA lane order. The tile belongs
// to one expert and holds at most one route per verifier position.
template<int N,int K>
__global__ void panel8(const int* ends,const Tile* tiles,Expert bank,const I* x,
                       const float* xs,B* y,int rank,const int* tokens) {
    using namespace rcptc_device;
    using Line=int __attribute__((ext_vector_type(4)));
    if(int(blockIdx.y)>=tiles[0].expert) return;
    Tile tile=tiles[blockIdx.y+1];
    if(tile.expert/128!=rank) return;
    int e=tile.expert%128,lane=threadIdx.x%32,wave=threadIdx.x/32;
    int col=blockIdx.x*64+wave*16,slot=frag_c(lane);
    int row=tile.start+slot;
    bool active=row<ends[tile.expert];
    int index=active?row:tile.start;
    int src=tokens?tokens[index]:index;
    auto scales=bank.scales+e*(N+K/128);
    auto input=reinterpret_cast<const i2v*>(x+src*K);
    __shared__ i2v panel[4][16][17];
    f8v acc{};
    for(int g=0;g<K/128;g++) {
        Line lines[4];
#pragma unroll
        for(int i=0;i<4;i++) {
            int c=col+i*4+lane/8;
            auto w=bank.cache+(e*N+c)*K+g*128;
            lines[i]=reinterpret_cast<const Line*>(w)[lane%8];
        }
        // All control-flow exits before the barriers are CTA-uniform.
        if(g) __syncthreads();
#pragma unroll
        for(int i=0;i<4;i++) {
            auto storage=panel[wave][i*4+lane/8]+2*(lane%8);
            storage[0]=i2v{lines[i][0],lines[i][1]};
            storage[1]=i2v{lines[i][2],lines[i][3]};
        }
        __syncthreads();
        f8v raw{};
#pragma unroll
        for(int i=0;i<8;i++) {
            int word=2*i+lane/16;
            raw=mma_i8(panel[wave][slot][word],input[g*16+word],raw);
        }
        auto ints=__builtin_bit_cast(i8v,raw);
        float scale=xs[src*(K/128)+g]*scales[N+g];
#pragma unroll
        for(int j=0;j<8;j++) acc[j]+=ints[j]*scale;
    }
    if(active) for(int j=0;j<8;j++) {
        int c=col+acc_row(lane,j);
        y[row*N+c]=b(acc[j]*scales[c]);
    }
}

template<int N,int K,bool Cached,bool Owned=false>
inline void tile_mm(hipStream_t s,const int* ends,const Tile* tiles,int rows,Expert bank,
                    const I* x,const float* xs,B* y,int pitch=N,int offset=0,
                    int rank=0,const int* tokens=nullptr) {
    expert_tiles<N,K,Cached,Owned><<<dim3(N/64,tile_capacity(rows)),128,0,s>>>(
        ends,tiles,bank,x,xs,y,pitch,offset,rank,tokens);
}
}
