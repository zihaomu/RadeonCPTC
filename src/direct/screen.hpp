// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "ops.hpp"

namespace direct {
// This index is auxiliary. Only the original BF16 dot can win an argmax.
// Quantization error is measured from the actual reconstructed vectors.
struct ScreenNorm {float scale,norm,error;};
template<bool Tile=false>
__global__ void screen_pack(const B* src,I* dst,ScreenNorm* meta) {
    int r=blockIdx.x,t=threadIdx.x;
    src+=r*2048;
    // 16 consecutive outputs, 16 consecutive K values per output. Each
    // matching wave reads one aligned 256-byte fragment in lane order.
    dst+=(Tile?(r&~15):r)*2048;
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
        int idx=Tile?(i/16)*256+(i%16/8)*128+(r%16)*8+i%8:i;
        dst[idx]=I(q);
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
__device__ inline void store_bounds(int acc,int r,int j,int n,const ScreenNorm* xn,
                                    const ScreenNorm* wn,B* lower,B* upper) {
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

// One wave owns 16 words and up to eight positions. WMMA accumulates
// signed bytes into INT32 without rescaling across K. Its worst-case
// magnitude is 2048 * 127^2. Only lanes 0..15 own live accumulator rows.
// Short windows duplicate one valid input instead of reading padding.
__global__ void screen_wmma(const I* x,const I* weights,const ScreenNorm* xn,
                            const ScreenNorm* wn,B* lower,B* upper,int n,int rows) {
    using namespace rcptc_device;
    int lane=threadIdx.x%32,group=blockIdx.x*4+threadIdx.x/32;
    if(group>=n/16) return;
    auto a=reinterpret_cast<const i2v*>(x)+min(lane%16,rows-1)*256+lane/16;
    auto w=reinterpret_cast<const i2v*>(weights)+group*4096+lane;
    f8v raw{};
#pragma unroll 8
    for(int k=0;k<128;k++) raw=mma_i8(a[k*2],w[k*32],raw);
    auto acc=__builtin_bit_cast(i8v,raw);
    if(lane<16) {
#pragma unroll
        for(int r=0;r<8;r++) if(r<rows)
            store_bounds(acc[r],r,group*16+lane,n,xn,wn,lower,upper);
    }
}
template<int Rows>
__global__ void screen_bounds(const I* x,const I* weights,const ScreenNorm* xn,
                              const ScreenNorm* wn,B* lower,B* upper,int n) {
    int j=blockIdx.x*8+threadIdx.x/32,lane=threadIdx.x%32;
    auto a=reinterpret_cast<const int*>(x);
    auto bq=reinterpret_cast<const int*>(weights+size_t(j)*2048);
    // The largest index is 485 MiB. Share each packed weight word across
    // the complete verification window, just as verify_mv does for BF16.
    int acc[Rows]{};
    for(int i=lane;i<512;i+=32) {
        int word=bq[i];
#pragma unroll
        for(int r=0;r<Rows;r++)
            acc[r]=__builtin_amdgcn_sudot4(true,a[r*512+i],true,word,acc[r],false);
    }
#pragma unroll
    for(int r=0;r<Rows;r++) {
        for(int d=16;d;d/=2) acc[r]+=__shfl_xor(acc[r],d,32);
        if(!lane) {
            store_bounds(acc[r],r,j,n,xn,wn,lower,upper);
        }
    }
}
__global__ void screen_maxima(const B* lower,int n,B* blocks) {
    int r=blockIdx.y;
    float peak=-INFINITY;
    for(int j=blockIdx.x*1024+threadIdx.x;j<min(n,int(blockIdx.x+1)*1024);j+=256)
        peak=fmaxf(peak,f(lower[r*n+j]));
    peak=reduce<true>(peak);
    if(!threadIdx.x) blocks[r*gridDim.x+blockIdx.x]=b(peak);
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
    B *lower,*maxima;
    float* threshold;
    bool tiled;
    bool fused=enabled("RCPTC_SCREEN_REDUCE");
    explicit ExactScreen(Matrix lm,bool wmma=enabled("RCPTC_SCREEN_WMMA")):
        storage(size_t(lm.n)*2100+(1<<20)),tiled(wmma && lm.n%16==0) {
        require(lm.k==2048 && lm.n%8==0 && !lm.packed,"screen requires BF16 vocabulary");
        weights=storage.take<I>(lm.n*2048);
        wn=storage.take<ScreenNorm>(lm.n);
        weight_bytes=storage.used;
        input=storage.take<I>(8*2048);
        xn=storage.take<ScreenNorm>(8);
        lower=storage.take<B>(8*lm.n);
        maxima=storage.take<B>(8*((lm.n+1023)/1024));
        threshold=storage.take<float>(8);
        if(tiled) screen_pack<true><<<lm.n,256>>>(lm.data,weights,wn);
        else screen_pack<<<lm.n,256>>>(lm.data,weights,wn);
        check(hipGetLastError());
        check(hipStreamSynchronize(nullptr));
    }
    void bounds(hipStream_t s,const B* x,Matrix lm,B* logits,int rows) {
        require((rows>0 && rows<=4) || rows==8,"bad screen width");
        screen_pack<<<rows,256,0,s>>>(x,input,xn);
        dim3 grid(lm.n/8,rows);
        if(tiled) {
            screen_wmma<<<(lm.n+63)/64,128,0,s>>>(input,weights,xn,wn,lower,logits,lm.n,rows);
        } else switch(rows) {
            case 1: screen_bounds<1><<<grid.x,256,0,s>>>(input,weights,xn,wn,lower,logits,lm.n);break;
            case 2: screen_bounds<2><<<grid.x,256,0,s>>>(input,weights,xn,wn,lower,logits,lm.n);break;
            case 3: screen_bounds<3><<<grid.x,256,0,s>>>(input,weights,xn,wn,lower,logits,lm.n);break;
            case 4: screen_bounds<4><<<grid.x,256,0,s>>>(input,weights,xn,wn,lower,logits,lm.n);break;
            case 8: screen_bounds<8><<<grid.x,256,0,s>>>(input,weights,xn,wn,lower,logits,lm.n);break;
            default: throw std::runtime_error("unsupported screening width");
        }
        int groups=(lm.n+1023)/1024;
        screen_maxima<<<dim3(groups,rows),256,0,s>>>(lower,lm.n,maxima);
        screen_threshold<<<rows,256,0,s>>>(maxima,groups,threshold);
        check(hipGetLastError());
    }
    void project(hipStream_t s,const B* x,Matrix lm,B* logits,int rows) {
        bounds(s,x,lm,logits,rows);
        screen_refine<<<dim3(lm.n/8,rows),256,0,s>>>(x,lm,threshold,logits);
        check(hipGetLastError());
    }
};
}
