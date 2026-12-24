// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "ops.hpp"

namespace direct {
// This index is auxiliary. Only the original BF16 dot can win an argmax.
// Quantization error is measured from the actual reconstructed vectors.
struct ScreenNorm {float scale,norm,error;};
__global__ void screen_pack(const B* src,I* dst,ScreenNorm* meta) {
    int r=blockIdx.x,t=threadIdx.x;
    src+=r*2048;
    dst+=r*2048;
    float peak=0;
    for(int i=t;i<2048;i+=256) {
        float v=f(src[i]);
        peak=isfinite(v)?fmaxf(peak,fabsf(v)):INFINITY;
    }
    peak=reduce<true>(peak);
    bool valid=peak<=0x1p48f;
    float scale=valid && peak>=0x1p-60f?peak/127.f:0.f;
    float energy=0,error=0;
    for(int i=t;i<2048;i+=256) {
        float x=valid?f(src[i]):0.f;
        int q=scale?int(fminf(127.f,fmaxf(-127.f,nearbyintf(x/scale)))):0;
        dst[i]=I(q);
        float d=x-q*scale;
        energy+=x*x;
        error+=d*d;
    }
    float norm=sqrtf(reduce(energy));
    float residual=sqrtf(reduce(error));
    if(!t) meta[r]={scale,valid?norm:INFINITY,residual};
}

// For x'=x-dx and w'=w-dw, the absolute error is at most
// ||dx|| ||w|| + ||dw|| (||x|| + ||dx||). The reference has 64 FMAs
// and 5 wave additions. Inflate for FP32 reductions and reconstruction.
// The additive floor covers tiny inputs whose squares may flush to zero.
__global__ void screen_bounds(const I* x,const I* weights,const ScreenNorm* xn,
                              const ScreenNorm* wn,B* lower,B* upper,int n) {
    int j=blockIdx.x*8+threadIdx.x/32,r=blockIdx.y,lane=threadIdx.x%32;
    auto a=reinterpret_cast<const int*>(x+r*2048);
    auto bq=reinterpret_cast<const int*>(weights+size_t(j)*2048);
    int acc=0;
    for(int i=lane;i<512;i+=32)
        acc=__builtin_amdgcn_sudot4(true,a[i],true,bq[i],acc,false);
    for(int d=16;d;d/=2) acc+=__shfl_xor(acc,d,32);
    if(!lane) {
        auto u=xn[r],v=wn[j];
        float score=float(acc)*u.scale*v.scale;
        float err=1.01f*(u.error*v.norm+v.error*(u.norm+u.error))
                 +0x1p-12f*(u.norm+0x1p-48f)*(v.norm+0x1p-48f)
                 +0x1p-52f*(u.norm+v.norm+1.f);
        int i=r*n+j;
        bool valid=isfinite(score) && isfinite(err);
        lower[i]=b(valid?score-err:-INFINITY);
        upper[i]=b(valid?score+err:INFINITY);
    }
}
__global__ void screen_threshold(const B* lower,int n,float* threshold) {
    int r=blockIdx.x;
    float peak=-INFINITY;
    for(int j=threadIdx.x;j<n;j+=256) peak=fmaxf(peak,f(lower[r*n+j]));
    peak=reduce<true>(peak);
    if(!threadIdx.x) threshold[r]=peak;
}
__global__ void screen_refine(const B* x,Matrix w,const float* threshold,B* logits) {
    int j=blockIdx.x*8+threadIdx.x/32,r=blockIdx.y,lane=threadIdx.x%32;
    int i=r*w.n+j;
    // Compare after BF16 rounding. Keep equality to preserve lowest-ID ties.
    float score=-INFINITY;
    if(f(logits[i])>=threshold[r]) score=dot(x+r*2048,w.data+size_t(j)*2048,2048);
    if(!lane) logits[i]=b(score);
}
struct ExactScreen {
    Arena storage;
    size_t weight_bytes;
    I *weights,*input;
    ScreenNorm *wn,*xn;
    B* lower;
    float* threshold;
    explicit ExactScreen(Matrix lm):storage(size_t(lm.n)*2100+(1<<20)) {
        require(lm.k==2048 && lm.n%8==0 && !lm.packed,"screen requires BF16 vocabulary");
        weights=storage.take<I>(lm.n*2048);
        wn=storage.take<ScreenNorm>(lm.n);
        weight_bytes=storage.used;
        input=storage.take<I>(8*2048);
        xn=storage.take<ScreenNorm>(8);
        lower=storage.take<B>(8*lm.n);
        threshold=storage.take<float>(8);
        screen_pack<<<lm.n,256>>>(lm.data,weights,wn);
        check(hipGetLastError());
        check(hipStreamSynchronize(nullptr));
    }
    void project(hipStream_t s,const B* x,Matrix lm,B* logits,int rows) {
        require(rows>0 && rows<=8,"bad screen width");
        screen_pack<<<rows,256,0,s>>>(x,input,xn);
        dim3 grid(lm.n/8,rows);
        screen_bounds<<<grid,256,0,s>>>(input,weights,xn,wn,lower,logits,lm.n);
        screen_threshold<<<rows,256,0,s>>>(lower,lm.n,threshold);
        screen_refine<<<grid,256,0,s>>>(x,lm,threshold,logits);
        check(hipGetLastError());
    }
};
}
