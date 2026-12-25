// SPDX-License-Identifier: Apache-2.0
// CPU reconstruction check for Direct's Qwen4 affine output.weight.
// The metric covers weight error only. Draft ranking also depends on activations.
#include "../src/rad.hpp"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <stdexcept>

namespace {
float expand(unsigned x) {
    unsigned u=x<<16;
    float r;
    std::memcpy(&r,&u,4);
    return r;
}
float round_bf16(float v) {
    unsigned u;
    std::memcpy(&u,&v,4);
    return expand((u+0x7fffu+((u>>16)&1))>>16);
}
float wave_sum(float* a) {
    for(int d=16;d;d/=2) for(int i=0;i<d;i++) a[i]+=a[i+d];
    return a[0];
}
}

int main(int argc,char** argv) try {
    if(argc!=2) throw std::runtime_error("usage: direct-head-error MODEL.rad");
    rcptc::Rad model(argv[1]);
    const auto& lm=model.get("output.weight");
    constexpr int n=248320,k=2048;
    const auto& p=lm.planes;
    if(lm.scheme!="affine" || !lm.transform.empty() || lm.shape!=std::vector<uint64_t>{n,k} ||
       p.size()!=2 || p[0].type!=8 || p[1].type!=3 || p[0].bytes!=n*k || p[1].bytes!=2*n*k/128)
        throw std::runtime_error("expected Qwen4 group-128 INT8 LM head with BF16 scales");
    auto x=reinterpret_cast<const int8_t*>(p[0].data);
    double l2=0,e4=0,e2=0;
#pragma omp parallel for schedule(static) reduction(+:l2,e4,e2)
    for(int g=0;g<n*k/128;g++) {
        float values[128],peak=0;
        uint16_t gain;
        std::memcpy(&gain,p[1].data+2*g,2);
        for(int j=0;j<128;j++) {
            float a=round_bf16(x[128*g+j]*expand(gain));
            values[j]=a;
            peak=std::max(peak,std::abs(a));
        }
        float scale=peak/3.f,base=peak/7.f;
        int quant[128];
        for(int i=0;i<3;i++) {
            float u[32]{},d[32]{};
            for(int j=0;j<128;j++) {
                float a=values[j];
                int q=(std::abs(a)>2*scale?3:1)*(a<0?-1:1);
                quant[j]=q;
                u[j/4]+=q*a;
                d[j/4]+=q*q;
            }
            scale=wave_sum(u)/wave_sum(d);
        }
        for(int j=0;j<128;j++) {
            float v=values[j],v2=quant[j]*scale;
            float v4=base>0?std::clamp(nearbyintf(v/base),-7.f,7.f)*base:0;
            l2+=double(v)*v;
            e2+=double(v-v2)*(v-v2);
            e4+=double(v-v4)*(v-v4);
        }
    }
    if(!(l2>0) || !std::isfinite(l2+e2+e4)) throw std::runtime_error("invalid projection norm");
    std::printf("{\"values\":%d,\"groups\":%d,\"w4\":{\"bytes\":%d,\"relative_l2\":%.8f},"
                "\"w2\":{\"bytes\":%d,\"relative_l2\":%.8f}}\n",
                n*k,n*k/128,n*1088,std::sqrt(e4/l2),n*576,std::sqrt(e2/l2));
} catch(const std::exception& ex) {
    std::fprintf(stderr,"%s\n",ex.what());
    return 1;
}
