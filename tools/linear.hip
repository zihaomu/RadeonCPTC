// SPDX-License-Identifier: Apache-2.0
#include "radeoncptc/codec.hpp"
#include "radeoncptc/hip.h"
#include <hip/hip_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string_view>

namespace {
constexpr unsigned N=2048,K=256;
void check(int rc) {
    if (rc) throw std::runtime_error(rcptc_error(rc));
}
template<typename T> struct Buffer {
    T* ptr=nullptr;
    explicit Buffer(size_t n) { check(hipMalloc(&ptr,n*sizeof(T))); }
    explicit Buffer(const std::vector<T>& host): Buffer(host.size()) {
        check(hipMemcpy(ptr,host.data(),host.size()*sizeof(T),hipMemcpyHostToDevice));
    }
    Buffer(const Buffer&)=delete;
    ~Buffer() { (void)hipFree(ptr); }
};

void quantize(float* block,bool rotate,int8_t* q,float& scale) {
    if (rotate) {
        for(unsigned d=1;d<128;d*=2)
            for(unsigned r=0;r<128;r+=2*d)
                for(unsigned j=r;j<r+d;++j) {
                    float a=block[j], b=block[j+d];
                    block[j]=a+b;
                    block[j+d]=a-b;
                }
    }
    float amax=0;
    for(unsigned j=0;j<128;++j) {
        if (!std::isfinite(block[j])) throw std::invalid_argument("non-finite activation");
        amax=std::max(amax,std::abs(block[j]));
    }
    scale=amax/127;
    for(unsigned j=0;j<128;++j)
        q[j]=scale ? int8_t(std::clamp(std::nearbyint(block[j]/scale),-127.f,127.f)) : 0;
}
}  // namespace

int main(int argc,char** argv) try {
    bool rotate=argc==5 && std::string_view(argv[4])=="--fwht128";
    if (argc!=4 && !rotate)
        throw std::invalid_argument("usage: rcptc-linear weights.rcptc x.f32 y.bf16 [--fwht128]");
    auto t=rcptc::Tensor::load(argv[1]);
    if(t.n!=N || t.k!=K || t.bits!=4) throw std::invalid_argument("expected CPTC4 [2048,256]");
    const auto len=std::filesystem::file_size(argv[2]);
    if (!len || len%(K*4) || len/(K*4)>1048576) throw std::invalid_argument("invalid input shape");
    if (std::filesystem::exists(argv[3])) throw std::invalid_argument("output exists");
    const int32_t m=len/(K*4);
    std::vector<float> inp(len/4), xs(m*2);
    std::ifstream input(argv[2],std::ios::binary);
    if (!input.read(reinterpret_cast<char*>(inp.data()),len)) throw std::runtime_error("short read");
    std::vector<int8_t> x(inp.size());
    for(int i=0;i<m*2;++i)
        quantize(inp.data()+128*i,rotate,x.data()+128*i,xs[i]);
    Buffer<uint32_t> w(t.device_words());
    Buffer<float> s(t.device_scales()), gain(xs);
    Buffer<int8_t> a(x);
    Buffer<uint16_t> dst(size_t(m)*N);
    int32_t offsets[]={0,m};
    rcptc_plan* raw=nullptr;
    check(rcptc_create(&raw,N,K,1,offsets,w.ptr,s.ptr));
    std::unique_ptr<rcptc_plan,decltype(&rcptc_destroy)> plan(raw,rcptc_destroy);
    check(rcptc_run(raw,a.ptr,gain.ptr,dst.ptr,nullptr));
    check(hipDeviceSynchronize());
    std::vector<uint16_t> out(size_t(m)*N);
    check(hipMemcpy(out.data(),dst.ptr,out.size()*2,hipMemcpyDeviceToHost));
    std::unique_ptr<FILE,decltype(&fclose)> file(fopen(argv[3],"wbx"),fclose);
    if (!file || fwrite(out.data(),2,out.size(),file.get())!=out.size() || fflush(file.get()))
        throw std::runtime_error("cannot write output");
    std::cout<<"BF16 ["<<m<<","<<N<<"]\n";
} catch (const std::exception& ex) {
    std::cerr<<ex.what()<<'\n';
    return 1;
}
