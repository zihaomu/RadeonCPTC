// SPDX-License-Identifier: Apache-2.0
#include "radeoncptc/codec.hpp"
#include "radeoncptc/hip.h"
#include <hip/hip_runtime.h>
#include <cmath>
#include <cstring>
#include <iostream>
#include <random>
#include <stdexcept>

namespace {
void check(int status) {
    if (status) throw std::runtime_error(rcptc_error(status));
}
template<class T> struct Device {
    T* p=nullptr;
    explicit Device(size_t count) { check(hipMalloc(&p,count*sizeof(T))); }
    explicit Device(const std::vector<T>& v):Device(v.size()) {
        check(hipMemcpy(p,v.data(),v.size()*sizeof(T),hipMemcpyHostToDevice));
    }
    Device(const Device&)=delete;
    ~Device() { (void)hipFree(p); }
};
uint16_t bf16(float v) {
    uint32_t u;
    std::memcpy(&u,&v,4);
    return (u+0x7fff+((u>>16)&1))>>16;
}
constexpr int N=2048,K=256,E=5;
}

int main() try {
    std::mt19937 rng(1107);
    std::vector<uint32_t> wt;
    std::vector<float> scales;
    std::vector<int8_t> levels;
    for (int e=0;e<E;++e) {
        rcptc::Tensor t{N,K,4,{}, {1,.5f}, {}};
        for(int i=0;i<N;++i) t.rows.push_back((rng()%17)*.03125f);
        for(int i=0;i<N*K/2;++i) t.codes.push_back(rng());
        auto w=t.device_words();
        auto s=t.device_scales();
        auto v=t.levels();
        wt.insert(wt.end(),w.begin(),w.end());
        scales.insert(scales.end(),s.begin(),s.end());
        levels.insert(levels.end(),v.begin(),v.end());
    }
    std::vector<uint32_t> padded(E*65600,0xbadbad);
    std::vector<float> gains(E*2112,-1.0f);
    for (int i=0;i<E;++i) {
        std::memcpy(padded.data()+i*65600,wt.data()+i*65536,65536*4);
        std::memcpy(gains.data()+i*2112,scales.data()+i*2050,2050*4);
    }
    Device<uint32_t> PW(padded);
    Device<float> PS(gains);
    Device<uint32_t> W(wt);
    Device<float> S(scales);
    rcptc_plan* p=nullptr;
    int32_t bad[]={0,2,1};
    if (!rcptc_create_strided(&p,N,K,2,nullptr,PW.p,65537,PS.p,2112) ||
        !rcptc_create_strided(&p,N,K,2,nullptr,PW.p,65600,PS.p,2049) ||
        !rcptc_create(&p,N,384,1,bad,W.p,S.p) || !rcptc_create(&p,N,K,2,bad,W.p,S.p) ||
        !rcptc_run(nullptr,nullptr,nullptr,nullptr,nullptr))
        throw std::runtime_error("invalid call accepted");

    hipStream_t stream;
    check(hipStreamCreateWithFlags(&stream,hipStreamNonBlocking));
    size_t checked=0;
    for (int m:{1,2,3,4,8,15,16,17,31,32,33,63,64,65,127,128,129,159,160,257,1024,2048}) {
        const int experts=m%2 ? E : 1;
        const int32_t off[]={0,0,m/3,m/3,m-1,m}, dense[]={0,m};
        auto offsets=experts==1 ? dense : off;
        check(rcptc_create(&p,N,K,experts,offsets,W.p,S.p));
        std::vector<int8_t> x(m*K);
        std::vector<float> xs(m*2);
        // Exact products through the biased FP32 accumulator.
        for(auto& z:x) z=(int(rng()%31)-15)*8;
        for(int i=0;i<m;++i) { xs[2*i]=(i&1)?1:2; xs[2*i+1]=(i&1)?2:1; }
        Device<int8_t> X(x);
        Device<float> XS(xs);
        Device<uint16_t> Y(m*N);
        check(hipMemset(Y.p,0xff,m*N*2));
        hipGraph_t graph;
        hipGraphExec_t exec;
        check(hipStreamBeginCapture(stream,hipStreamCaptureModeGlobal));
        check(rcptc_run(p,X.p,XS.p,Y.p,stream));
        check(hipStreamEndCapture(stream,&graph));
        check(hipGraphInstantiate(&exec,graph,nullptr,nullptr,0));
        check(hipGraphLaunch(exec,stream));
        check(hipStreamSynchronize(stream));
        std::vector<uint16_t> y(m*N);
        check(hipMemcpy(y.data(),Y.p,m*N*2,hipMemcpyDeviceToHost));
        check(hipGraphExecDestroy(exec));
        check(hipGraphDestroy(graph));
        check(rcptc_destroy(p));
        // Keep weights and graph fixed while the prefix sum changes in memory.
        check(rcptc_create_strided(&p,N,K,experts,nullptr,PW.p,65600,PS.p,2112));
        const size_t need=rcptc_workspace_size(p,m);
        if (need==SIZE_MAX || rcptc_workspace_size(p,0)!=SIZE_MAX ||
            rcptc_run(p,X.p,XS.p,Y.p,stream)==0) throw std::runtime_error("bad plan state");
        Device<int32_t> prefix(experts+1);
        Device<uint8_t> scratch(need ? need : 1);
        auto launch=[&](size_t bytes) {
            return rcptc_run_routed(p,m,prefix.p,X.p,XS.p,Y.p,
                                    need ? scratch.p : nullptr,bytes,stream);
        };
        if (need && !launch(need-1)) throw std::runtime_error("accepted short workspace");
        check(hipStreamBeginCapture(stream,hipStreamCaptureModeGlobal));
        check(launch(need));
        check(hipStreamEndCapture(stream,&graph));
        check(hipGraphInstantiate(&exec,graph,nullptr,nullptr,0));
        std::vector<uint16_t> replay(m*N);
        auto run=[&](const int32_t* off) {
            check(hipMemcpy(prefix.p,off,(experts+1)*4,hipMemcpyHostToDevice));
            check(hipMemsetAsync(Y.p,0xff,m*N*2,stream));
            check(hipGraphLaunch(exec,stream));
            check(hipStreamSynchronize(stream));
            check(hipMemcpy(replay.data(),Y.p,m*N*2,hipMemcpyDeviceToHost));
        };
        run(offsets);
        if(replay!=y) throw std::runtime_error("routed output differs from static plan");
        std::vector<int32_t> skew(experts+1,m);
        skew[0]=0;
        run(skew.data());
        check(hipGraphExecDestroy(exec));
        check(hipGraphDestroy(graph));
        check(rcptc_destroy(p));
        auto compare=[&](const auto& actual,const int32_t* offsets) {
            for(int e=0;e<experts;++e) for(int i=offsets[e];i<offsets[e+1];++i)
                for(int j=0;j<N;++j) {
                    float v=0;
                    for(int h=0;h<2;++h) {
                        int d=0;
                        for(int k=h*128;k<(h+1)*128;++k)
                            d+=int(x[i*K+k])*int(levels[(e*N+j)*K+k]);
                        v+=d*xs[2*i+h]*scales[e*(N+2)+N+h];
                    }
                    auto ref=bf16(v*scales[e*(N+2)+j]);
                    if(actual[i*N+j]!=ref) {
                        std::cerr<<"M="<<m<<" e="<<e<<" i="<<i<<" j="<<j<<" got "
                                 <<actual[i*N+j]<<" expected "<<ref<<"\n";
                        throw std::runtime_error("scalar comparison failed");
                    }
                    ++checked;
                }
        };
        compare(y,offsets);
        compare(replay,skew.data());
    }
    check(hipStreamDestroy(stream));
    std::cout<<checked<<" BF16 elements match the scalar reference, HIP graph replay passed\n";
} catch(const std::exception& err) {
    std::cerr<<err.what()<<"\n";
    return 1;
}
