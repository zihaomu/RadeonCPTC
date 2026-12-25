// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "../src/direct/dflash.hpp"
#include <numeric>
#include <random>

// Optional operator timings for direct_gpu_test. Warm repeatedly, then
// alternate the launch order within pairs. Do not sum these into E2E time.
namespace direct::bench {
template<class A,class B>
void paired(const char* name,A reference,B candidate) {
    JoinTrace::Stamp begin,end;
    auto time=[&](auto launch) {
        begin.record(nullptr);
        for(int i=0;i<32;i++) launch();
        end.record(nullptr);
        check(hipGetLastError());
        check(hipEventSynchronize(end.e));
        return end.since(begin)/32;
    };
    time(reference);
    time(candidate);
    for(int i=0;i<10;i++) {
        float a,b;
        if(i%2) { b=time(candidate);a=time(reference); }
        else { a=time(reference);b=time(candidate); }
        std::cout<<"verify8="<<name<<" pair="<<i<<" base_us="<<a<<" variant_us="<<b<<'\n';
    }
}

// Keep exactly the scalar GEMV summation tree for each row. Tiling rows
// within one iteration changes load scheduling and register pressure only.
template<int K,int Lanes>
__global__ void packet(const B* __restrict__ x,Matrix w,B* __restrict__ y) {
    int j=blockIdx.x*(blockDim.x/32)+threadIdx.x/32;
    int lane=threadIdx.x%32;
    float sum[8]{};
#pragma unroll 1
    for(int i=lane*8;i<K;i+=256) {
        Vec weight=*reinterpret_cast<const Vec*>(w.data+size_t(j)*K+i);
#pragma unroll
        for(int r=0;r<8;r+=Lanes) {
            Vec a[Lanes];
#pragma unroll
            for(int t=0;t<Lanes;t++) a[t]=*reinterpret_cast<const Vec*>(x+(r+t)*K+i);
#pragma unroll
            for(int d=0;d<8;d++) {
                float v=f(weight[d]);
#pragma unroll
                for(int t=0;t<Lanes;t++) sum[r+t]=fmaf(v,f(a[t][d]),sum[r+t]);
            }
        }
    }
#pragma unroll
    for(int r=0;r<8;r++) {
        float val=wave_sum(sum[r]);
        if(!lane) y[r*w.n+j]=b(val);
    }
}
template<int K>
void test_packet(B* x,Matrix w,B* y,Arena& pool) {
    auto z=pool.take<B>(w.n*8);
    auto control=[&]{verify_mv<8><<<w.n/8,256>>>(x,w,y);};
    auto test=[&](const char* label,auto variant) {
        control();
        variant();
        std::vector<B> a(w.n*8),b(w.n*8);
        check(hipMemcpy(a.data(),y,a.size()*2,hipMemcpyDeviceToHost));
        check(hipMemcpy(b.data(),z,b.size()*2,hipMemcpyDeviceToHost));
        require(a==b,"candidate reordered sum");
        paired((std::to_string(K)+label).c_str(),control,variant);
    };
    test("_x2",[&]{packet<K,2><<<w.n/4,128>>>(x,w,z);});
    test("_x4",[&]{packet<K,4><<<w.n/4,128>>>(x,w,z);});
    test("_x8",[&]{packet<K,8><<<w.n/4,128>>>(x,w,z);});
    test("_x8wide",[&]{packet<K,8><<<w.n/8,256>>>(x,w,z);});
}
inline void verify8() {
    Arena pool(176<<20);
    std::mt19937 rng(531);
    auto data=[&](size_t n) {
        std::vector<B> x(n);
        for(auto& a:x) a=pack_bf((int(rng()%2001)-1000)*.001f);
        return pool.upload<B>(x.data(),n);
    };
    Matrix inz{data(12288*2048),12288,2048},ab{data(64*2048),64,2048};
    Matrix qg{inz.data,8192,2048},k{inz.data+8192*2048,512,2048};
    Matrix v{k.data+512*2048,512,2048},index{v.data+512*2048,640,2048};
    Matrix out{inz.data,2048,4096};
    auto x=data(8*4096),y=pool.take<B>(8*12352);
    paired("gdn",[&]{gdn_project<8><<<12352/8,256>>>(x,inz,ab,y,y+8*12288);},
                 [&]{quad_gdn8<<<12352/16,128>>>(x,inz,ab,y,y+8*12288);});
    paired("qsa",[&]{qsa_inputs<8><<<9856/8,256>>>(x,qg,k,v,index,y,y+8*8192,y+8*8704,y+8*9216);},
                 [&]{quad_qsa8<<<9856/16,128>>>(x,qg,k,v,index,y,y+8*8192,y+8*8704,y+8*9216);});
    paired("out",[&]{verify_mv<8><<<256,256>>>(x,out,y);},
                 [&]{quad_mv8<<<128,128>>>(x,out,y);});

    test_packet<2048>(x,inz,y,pool);
    test_packet<4096>(x,out,y,pool);
    auto bytes=[&](int n) {
        std::vector<I> a(n);
        for(auto& v:a) v=int(rng()%255)-127;
        return pool.upload<I>(a.data(),n);
    };
    auto gains=[&](int n) {
        std::vector<float> values(n);
        for(auto& v:values) v=(1+rng()%100)*.0003f;
        return pool.upload<float>(values.data(),n);
    };
    Expert gu{nullptr,gains(32*1040),nullptr,bytes(32*1024*2048)};
    Expert down{nullptr,gains(32*2052),nullptr,bytes(32*2048*512)};
    auto input=bytes(8*2048),mid=bytes(64*512);
    auto xs=gains(8*16),ms=gains(64*4);
    auto output=pool.take<B>(64*2048);
    int ids[64],indices[64];
    std::iota(indices,indices+64,0);
    auto inv=pool.upload<int>(indices,64);
    for(int experts:{32,8}) {
        // Four of the eight routes per token are owned by this rank.
        for(int j=0;j<64;j++) ids[j]=j%2?128+j/2:(j/2)%experts;
        auto routes=pool.upload<int>(ids,64);
        paired(experts==32?"gate32":"gate8",
            [&]{owned_gate<<<dim3(4,64),256>>>(gu,routes,inv,input,xs,mid,ms,0);},
            [&]{vector_gate8<<<dim3(4,64),512>>>(gu,routes,inv,input,xs,mid,ms,0);});
        paired(experts==32?"down32":"down8",
            [&]{cached_mv<2048,512,false,true><<<dim3(256,64),128>>>(down,routes,inv,mid,ms,output,2048,0);},
            [&]{vector_down8<<<dim3(64,64),256>>>(down,routes,inv,mid,ms,output,0,Protected{},nullptr);});
    }
}
}
