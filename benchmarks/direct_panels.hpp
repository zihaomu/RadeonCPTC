// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "direct_verify8.hpp"

namespace direct::bench {
// Half of 64 routes active on this owner. Compare the same grouped
// arithmetic with no binning, shared branch, P2P, or activation overhead.
template<int N,int K>
inline void expert_panels() {
    Arena pool(96<<20);
    std::mt19937 rng(4923);
    auto upload=[&](auto& v) {
        return pool.upload<typename std::decay_t<decltype(v)>::value_type>(v.data(),v.size());
    };
    std::vector<I> weights(32*N*K),x(32*K);
    std::vector<float> scales(32*(N+K/128)),gains(32*K/128);
    std::vector<int> order(32);
    for(auto& q:weights) q=I(int(rng()%255)-127);
    for(auto& q:x) q=I(int(rng()%255)-127);
    for(auto& s:scales) s=(1+rng()%127)*.0002f;
    for(auto& s:gains) s=(1+rng()%127)*.0001f;
    Expert bank{nullptr,upload(scales),nullptr,upload(weights)};
    auto a=upload(x);
    auto g=upload(gains);
    auto y=pool.take<B>(32*N),z=pool.take<B>(32*N);
    auto tiles=pool.take<Tile>(65);
    for(int reuse:{1,2,8}) {
        std::vector<int> ranges(256,64);
        for(int i=0;i<128;i++) {
            ranges[i]=std::min((i+1)*reuse,32);
            ranges[i+128]=32+ranges[i];
        }
        for(int i=0;i<32;i++) order[i]=i%8;
        auto ends=upload(ranges);
        auto tokens=N==1024?upload(order):nullptr;
        pack_tiles<<<1,256>>>(ends,tiles);
        auto base=[&]{tile_mm<N,K,true,true>(nullptr,ends,tiles,64,bank,a,g,y,N,0,0,tokens);};
        auto panel=[&]{panel8<N,K><<<dim3(N/64,64),128>>>(ends,tiles,bank,a,g,z,0,tokens);};
        base();
        panel();
        std::vector<B> left(32*N),right(32*N);
        check(hipMemcpy(left.data(),y,left.size()*sizeof(B),hipMemcpyDeviceToHost));
        check(hipMemcpy(right.data(),z,right.size()*sizeof(B),hipMemcpyDeviceToHost));
        require(left==right,"eight-row panel changed expert arithmetic");
        auto name=(N==1024?"gate_x":"down_x")+std::to_string(reuse);
        paired(name.c_str(),base,panel);
    }
}

__global__ void fill_panel(B* data,int n,unsigned seed) {
    int i=blockIdx.x*256+threadIdx.x;
    if(i<n) {
        unsigned u=(unsigned(i)+seed)*2654435769u;
        u^=u>>15;
        data[i]=b((int(u%2047)-1023)*0.0001f);
    }
}

inline void panels() {
    expert_panels<1024,2048>();
    expert_panels<2048,512>();
    constexpr int n=124160,k=2048,m=8;
    Arena pool(512<<20);
    Matrix lm{pool.take<B>(n*k),n,k};
    auto x=pool.take<B>(m*k);
    auto out=pool.take<B>(n*m);
    auto blocks=pool.take<Candidate>(n*m/256);
    fill_panel<<<n*k/256,256>>>(lm.data,n*k,0);
    fill_panel<<<m*k/256,256>>>(x,m*k,1573926409u);
    ExactScreen coarse(lm,true,false),residual(lm,true,true);
    auto control=[&]{screen_blocks(nullptr,coarse,x,lm,out,blocks,m,0);};
    auto test=[&]{screen_blocks(nullptr,residual,x,lm,out,blocks,m,0);};
    auto best=[&] {
        std::vector<Candidate> items(m*n/256);
        check(hipMemcpy(items.data(),blocks,items.size()*sizeof(Candidate),hipMemcpyDeviceToHost));
        std::vector<std::pair<float,int>> rows(m,{-INFINITY,0});
        for(int i=0;i<int(items.size());i++)
            rows[i/(n/256)]=std::max(rows[i/(n/256)],{items[i].value,-items[i].id});
        return rows;
    };
    control();
    auto expected=best();
    test();
    require(best()==expected,"residual panel changed vocabulary winner");
    paired("screen8",control,test);
}
}
