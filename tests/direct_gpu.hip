// SPDX-License-Identifier: Apache-2.0
#include "../src/direct/attention.hpp"
#include "../src/direct/moe.hpp"
#include <numeric>
#include <random>

namespace {
using namespace direct;

template<class T> std::vector<T> host(const T* ptr,size_t count) {
    std::vector<T> ret(count);
    check(hipMemcpy(ret.data(),ptr,count*sizeof(T),hipMemcpyDeviceToHost));
    return ret;
}

// Expert IDs 0..7 in deliberately non-sorted order. The other 248 runs are
// empty, so neither implementation may access weights for them.
template<int N,int K>
void check_mv() {
    Arena space(32<<20);
    std::mt19937 rng(713);
    std::vector<unsigned> words(N*K);
    std::vector<float> scales(8*(N+K/128)),xs(8*K/128);
    std::vector<I> table(65536),a(8*K);
    for(auto& w:words) w=rng();
    for(auto& s:scales) s=(1+rng()%100)*0.00031f;
    for(auto& s:xs) s=(1+rng()%100)*0.00019f;
    for(auto& v:a) v=int(rng()%255)-127;
    for(int i=0;i<65536;i++) table[i]=N==2048?rcptc::level(i):I(int(rng()%255)-127);
    auto load=[&](auto& x) {
        return space.upload<typename std::decay_t<decltype(x)>::value_type>(x.data(),x.size());
    };
    Expert bank{load(words),load(scales),load(table)};
    std::vector<int> ids{2,7,0,1,3,6,4,5},ends(256,8);
    for(int i=0;i<8;i++) ends[i]=i+1;
    auto routes=load(ids);
    auto quant=load(a);
    auto gain=load(xs);
    auto ref=space.take<B>(8*N),got=space.take<B>(8*N);
    quantized(nullptr,bank,load(ends),8,N,K,quant,gain,ref);
    expert_mv<N,K><<<dim3(N/8,8),128>>>(bank,routes,routes,quant,gain,got);
    check(hipGetLastError());
    require(host(ref,8*N)==host(got,8*N),"expert GEMV differs from WMMA");
}

void check_selection() {
    Arena space(2<<20);
    for(int visible:{1,2048,2051,2052,2055,131071,262144}) {
        for(bool tied:{false,true}) {
            Mark reset(space);
            int n=visible/4;
            std::vector<float> data(n+1);
            for(int i=0;i<n;i++) data[i]=tied?0.f:float((i*1103)%799)/17.f;
            std::vector<int> expected;
            if(n>512) {
                std::vector<int> order(n);
                std::iota(order.begin(),order.end(),0);
                std::stable_sort(order.begin(),order.end(),[&](int a,int b){return data[a]>data[b];});
                for(int j=0;j<2048;j++) expected.push_back(order[j/4]*4+j%4);
            }
            for(int j=n>512?n*4:0;j<visible;j++) expected.push_back(j);
            KV cache{};
            Step step{0,visible-1};
            cache.step=space.upload<Step>(&step,1);
            auto ids=space.take<int>(window);
            auto scores=space.upload<float>(data.data(),data.size());
            select_blocks<<<1,256>>>(cache,scores,n,ids);
            check(hipGetLastError());
            require(host(ids,expected.size())==expected,"causal top-512 or tail mismatch");
        }
    }
}
}
int main() try {
    check_mv<1024,2048>();
    check_mv<2048,512>();
    check_selection();
    return 0;
} catch(const std::exception& ex) {
    std::cerr<<ex.what()<<'\n';
    return 1;
}
