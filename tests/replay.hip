// SPDX-License-Identifier: Apache-2.0
#include "radeoncptc/codec.hpp"
#include "radeoncptc/hip.h"
#include <hip/hip_runtime.h>
#include <cmath>
#include <cstring>
#include <iostream>
#include <random>
#include <stdexcept>

#include <algorithm>
#include <fstream>
#include <numeric>
#include "../src/rad.hpp"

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
constexpr int N=2048, Rows=64;
using namespace std;
vector<uint16_t> replay(const rcptc::Rad& model, const vector<int>& ids, int layer, int tp, int rank) {
    const int k=512/tp, groups=k/128;
    vector<int> order(Rows);
    iota(order.begin(),order.end(),0);
    stable_sort(order.begin(),order.end(),[&](int i,int j){return ids[i]<ids[j];});
    vector<int> offsets, experts;
    vector<uint32_t> words;
    vector<float> scales;
    vector<int8_t> x,levels;
    for(int row=0;row<Rows;++row) {
        int id=ids[order[row]];
        if(id<0 || id>=256) throw runtime_error("bad expert ID");
        if(!row || experts.back()!=id) {
            offsets.push_back(row);
            experts.push_back(id);
            auto t=model.down(layer,id,rank,tp);
            auto w=t.device_words();
            auto s=t.device_scales();
            auto q=t.levels();
            words.insert(words.end(),w.begin(),w.end());
            scales.insert(scales.end(),s.begin(),s.end());
            levels.insert(levels.end(),q.begin(),q.end());
        }
        // Deterministic A8 fixture in original route order, sliced across K.
        for(int c=0;c<k;++c) x.push_back((order[row]*103+(rank*k+c)*17)%255-127);
    }
    offsets.push_back(Rows);
    Device<uint32_t> W(words);
    Device<float> S(scales), A(vector<float>(Rows*groups,1.f/128));
    Device<int8_t> X(x);
    Device<int> O(offsets);
    Device<uint16_t> Y(Rows*N);
    rcptc_plan* plan=nullptr;
    check(rcptc_create(&plan,N,k,experts.size(),nullptr,W.p,S.p));
    hipStream_t stream;
    check(hipStreamCreateWithFlags(&stream,hipStreamNonBlocking));
    check(rcptc_run_uniform(plan,Rows,O.p,X.p,A.p,Y.p,stream));
    check(hipStreamSynchronize(stream));
    vector<uint16_t> actual(Rows*N),original(Rows*N);
    check(hipMemcpy(actual.data(),Y.p,actual.size()*2,hipMemcpyDeviceToHost));
    check(hipStreamDestroy(stream));
    check(rcptc_destroy(plan));
    for(size_t e=0;e<experts.size();++e) for(int i=offsets[e];i<offsets[e+1];++i)
        for(int j=0;j<N;++j) {
            float sum=0;
            auto s=scales.data()+e*(N+groups);
            for(int h=0;h<groups;++h) {
                int d=0;
                for(int c=h*128;c<h*128+128;++c)
                    d+=x[i*k+c]*levels[(e*N+j)*k+c];
                sum+=(d/128.f)*s[N+h];
            }
            if(bf16(sum*s[j])!=actual[i*N+j]) {
                cerr<<"expert="<<experts[e]<<" row="<<order[i]<<" channel="<<j<<"\n";
                throw runtime_error("scalar mismatch");
            }
            original[order[i]*N+j]=actual[i*N+j];
        }
    cout<<"tp="<<tp<<" rank="<<rank<<" layer="<<layer<<" experts="<<experts.size()
        <<" exact="<<original.size()<<"\n";
    return original;
}
}
int main(int argc,char** argv) try {
    if(argc!=4) throw runtime_error("expected MODEL ROUTES.i32 LAYER");
    rcptc::Rad model(argv[1]);
    vector<int> routes(Rows);
    if(!ifstream(argv[2],ios::binary).read(reinterpret_cast<char*>(routes.data()),4*Rows))
        throw runtime_error("short routes");
    int layer=stoi(argv[3]);
    for(int tp:{1,2}) for(int rank=0;rank<tp;++rank) replay(model,routes,layer,tp,rank);
} catch(const std::exception& e) {
    std::cerr<<e.what()<<"\n";
    return 1;
}
