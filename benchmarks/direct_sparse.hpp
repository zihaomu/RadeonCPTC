// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "direct_verify8.hpp"

namespace direct::bench {
// Real page stride, arbitrary map order and four heads. Avoid generating
// full KV tensors. Only complete index groups are read by these kernels.
__global__ void fill_index(KVPage* pages) {
    int t=threadIdx.x,pg=blockIdx.y,g=blockIdx.x;
    unsigned v=(pg*8192+g*128+t+1)*2654435769u;
    v^=v>>13;
    v*=0x85ebca6bu;
    pages[pg].index[g][t]=b((int(v%4093)-2046)*0.001f);
}

inline void sparse() {
    constexpr int pages=4096,m=128;
    Arena space(size_t(1)<<30);
    std::mt19937 rng(8703);
    std::vector<int> ids(pages);
    std::iota(ids.begin(),ids.end(),0);
    std::shuffle(ids.begin(),ids.end(),rng);
    std::vector<float> q(m*512);
    for(auto& a:q) a=(int(rng()%4001)-2000)*0.0007f;
    auto query=space.upload<float>(q.data(),q.size());
    auto cache=space.take<KVPage>(pages);
    auto table=space.upload<int>(ids.data(),pages);
    fill_index<<<dim3(64,pages),128>>>(cache);
    auto a=space.take<float>(m*262144),b=space.take<float>(m*262144);
    auto ref=space.take<int>(m*window),out=space.take<int>(m*window);
    for(int context:{131072,524288,1048576}) {
        int stride=context/4;
        Step step{0,context-m};
        KV kv{cache,table,space.upload<Step>(&step,1),nullptr,pages};
        auto old_score=[&]{index_scores<8><<<dim3(stride/128,m/8),128>>>(kv,query,a,stride,m);};
        auto new_score=[&]{paged_scores<<<dim3(stride/64,m/16),256>>>(kv,query,b,stride,m);};
        auto old_select=[&]{select_blocks<<<m,256>>>(kv,a,stride,ref);};
        auto new_select=[&]{select_waves<<<m,1024>>>(kv,b,stride,out);};
        check(hipMemset(a,0,m*stride*4));
        check(hipMemset(b,0,m*stride*4));
        check(hipMemset(ref,0xff,m*window*4));
        check(hipMemset(out,0xff,m*window*4));
        old_score();
        new_score();
        old_select();
        new_select();
        check(hipGetLastError());
        auto compare=[](auto x,auto y,int n) {
            std::vector<unsigned> u(n),v(n);
            check(hipMemcpy(u.data(),x,n*4,hipMemcpyDeviceToHost));
            check(hipMemcpy(v.data(),y,n*4,hipMemcpyDeviceToHost));
            require(u==v,"sparse microbenchmark reference mismatch");
        };
        compare(a,b,m*stride);
        compare(ref,out,m*window);
        paired(("scores"+std::to_string(context)).c_str(),old_score,new_score);
        paired(("select"+std::to_string(context)).c_str(),old_select,new_select);
    }
}
}
