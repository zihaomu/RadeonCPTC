// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "runtime.hpp"
namespace direct {
using Vec = B __attribute__((ext_vector_type(8)));

// One wave per output. The single-row path has no padding, library workspace,
// device allocation, or BLAS heuristic inside the captured graph.
__device__ inline float dot(const B* a,const B* w,int k) {
    float sum=0;
    for(int i=8*(threadIdx.x%32);i<k;i+=256) {
        Vec x=*reinterpret_cast<const Vec*>(a+i);
        Vec y=*reinterpret_cast<const Vec*>(w+i);
#pragma unroll
        for(int j=0;j<8;j++) sum=fmaf(f(x[j]),f(y[j]),sum);
    }
    return wave_sum(sum);
}
__global__ void gemv(const B* x,Matrix w,B* y) {
    int j=blockIdx.x*8+threadIdx.x/32;
    if(j>=w.n) return;
    float v=dot(x,w.data+size_t(j)*w.k,w.k);
    if(threadIdx.x%32==0) y[j]=b(v);
}
struct Math {
    rocblas_handle handle{};
    hipStream_t s;
    Arena& scratch;
    Math(hipStream_t stream,Arena& temp):s(stream),scratch(temp) {
        blas(rocblas_create_handle(&handle));
        blas(rocblas_set_stream(handle,s));
    }
    ~Math() {(void)rocblas_destroy_handle(handle);}
    void linear(const B* x,Matrix w,B* y,int rows) {
        if(rows==1) {
            gemv<<<(w.n+7)/8,256,0,s>>>(x,w,y);
        } else {
            float one=1,zero=0;
            constexpr auto type=rocblas_datatype_bf16_r;
            blas(rocblas_gemm_ex(handle,rocblas_operation_transpose,rocblas_operation_none,
                w.n,rows,w.k,&one,w.data,type,w.k,x,type,w.k,&zero,y,type,w.n,
                y,type,w.n,rocblas_datatype_f32_r,rocblas_gemm_algo_standard,0,0));
        }
    }
    B* proj(const B* x,Matrix w,int rows) {
        auto y=scratch.take<B>(size_t(rows)*w.n);
        linear(x,w,y,rows);
        return y;
    }
};
__global__ void embed_rows(const int* ids,const B* embedding,B* h) {
    int i=blockIdx.x*256+threadIdx.x;
    h[i]=embedding[ids[i/8192]*2048+i%2048];
}
__global__ void norm_hc(const B* h,const B* w,B* flat,float* z) {
    int base=blockIdx.x*2048;
    float sum=0;
    for(int i=threadIdx.x;i<2048;i+=256) {
        float v=f(h[base+i]);
        sum+=v*v;
    }
    float inv=rsqrtf(reduce(sum)/2048+1.e-6f);
    for(int i=threadIdx.x;i<2048;i+=256) {
        float v=f(h[base+i])*inv*(1+f(w[(base+i)%8192]));
        z[base+i]=v;
        flat[base+i]=b(v);
    }
}
__global__ void silu_quarter(B* x) {
    int i=blockIdx.x*256+threadIdx.x;
    x[i]=b(silu(f(b(f(x[i])/4))));
}
__global__ void collapse(const float* z,const B* mix,B* x) {
    int i=blockIdx.x*256+threadIdx.x, start=(i/2048)*8192+i%2048;
    float sum=0;
    for(int j=0;j<4;j++) {
        int k=start+2048*j;
        sum+=sigmoid(f(mix[k]))*z[k];
    }
    x[i]=b(sum/4);
}
inline void hc(Math& op,const Layer& l,const std::string& p,const B* h,B* x,B* g,int m) {
    Mark mark(op.scratch);
    auto flat=op.scratch.take<B>(m*8192);
    auto z=op.scratch.take<float>(m*8192);
    norm_hc<<<m*4,256,0,op.s>>>(h,l.get(p+"hc_norm").data,flat,z);
    auto hidden=op.proj(flat,l.get(p+"hc_down"),m);
    silu_quarter<<<m,256,0,op.s>>>(hidden);
    auto mix=op.proj(hidden,l.get(p+"hc_up"),m);
    collapse<<<m*8,256,0,op.s>>>(z,mix,x);
    if(g) op.linear(flat,l.get(p+"hc_inject"),g,m);
}
template<typename T>
__global__ void inject(B* h,const B* g,const T* y) {
    int i=blockIdx.x*256+threadIdx.x;
    int j=i/8192*2048+i%2048;
    float v;
    if constexpr(sizeof(T)==2) v=f(y[j]); else v=y[j];
    h[i]=b(f(h[i])+2*sigmoid(roundb(f(g[i/2048])/4))*v);
}

// Convolution history is owned by the recurrent slot. The scratch prefix
// stages just 3 (GDN) or 9 (PLE) rows and never copies the KV history.
template<int Stride>
__global__ void save_history(float* rows,float* history,const Step* step,int m,bool load) {
    int i=blockIdx.x*256+threadIdx.x;
    float* p=history+step->slot*(3*Stride*8192)+i;
    if(load) rows[i]=*p;
    else *p=rows[8192*m+i];
}
__global__ void conv4(const float* rows,const B* kernel,float* dst,int stride) {
    int i=blockIdx.x*256+threadIdx.x;
    auto w=kernel+(i%8192)*4;
    float v=0;
    for(int j=0;j<4;j++) v+=rows[i+j*stride*8192]*f(w[j]);
    dst[i]=silu(v);
}
__global__ void ple_gate(const B* h,const B* k,const B* v,const B* nwk,const B* nwq,
                         const B* nwv,float* value,float* normed) {
    int base=blockIdx.x*2048,wo=base%8192;
    float a=0,c=0;
    for(int j=threadIdx.x;j<2048;j+=256) {
        float t=f(k[base+j]),u=f(h[base+j]);
        a+=t*t;
        c+=u*u;
    }
    a=rsqrtf(reduce(a)/2048+1.e-6f);
    c=rsqrtf(reduce(c)/2048+1.e-6f);
    float p=0;
    for(int j=threadIdx.x;j<2048;j+=256)
        p+=(f(k[base+j])*a*(1+f(nwk[wo+j])))*(f(h[base+j])*c*(1+f(nwq[wo+j])));
    p=reduce(p)*0.02209708691f;
    float gate=sigmoid(p==0?0:copysignf(sqrtf(fmaxf(fabsf(p),1.e-6f)),p));
    float sum=0;
    for(int j=threadIdx.x;j<2048;j+=256) {
        float u=gate*f(v[blockIdx.x/4*2048+j]);
        value[base+j]=u;
        sum+=u*u;
    }
    float inv=rsqrtf(reduce(sum)/2048+1.e-6f);
    for(int j=threadIdx.x;j<2048;j+=256)
        normed[base+j]=value[base+j]*inv*(1+f(nwv[wo+j]));
}
__global__ void ple_residual(B* h,const float* value,const float* activated) {
    int i=blockIdx.x*256+threadIdx.x;
    h[i]=b(f(h[i])+value[i]+activated[i]);
}
inline void ple(Math& op,const Layer& l,const Step* step,float* state,const B* features,B* h,int m) {
    Mark mark(op.scratch);
    auto key=op.proj(features,l.get("ple_key"),m);
    auto val=op.proj(features,l.get("ple_value"),m);
    auto value=op.scratch.take<float>(m*8192);
    auto input=op.scratch.take<float>((m+9)*8192);
    auto out=op.scratch.take<float>(m*8192);
    save_history<3><<<9*32,256,0,op.s>>>(input,state,step,m,true);
    ple_gate<<<m*4,256,0,op.s>>>(h,key,val,l.get("ple_norm_key").data,l.get("ple_norm_query").data,
        l.get("ple_norm_conv").data,value,input+9*8192);
    conv4<<<m*32,256,0,op.s>>>(input,l.get("ple_conv").data,out,3);
    save_history<3><<<9*32,256,0,op.s>>>(input,state,step,m,false);
    ple_residual<<<m*32,256,0,op.s>>>(h,value,out);
}
__global__ void scan_input(const B* z,float* rows) {
    int i=blockIdx.x*256+threadIdx.x;
    rows[i]=f(z[i/8192*12288+i%8192]);
}
__global__ void prepare_scan(const float* conv,const B* ab,const B* log_a,const B* bias,
                             float* qk,float* v,float* decay,float* beta) {
    int row=blockIdx.y, head=blockIdx.x, t=threadIdx.x;
    float a=conv[row*8192+head*128+t];
    float norm=rsqrtf(reduce(a*a)+1.e-6f);
    qk[row*4096+head*128+t]=a*norm*(head<16?0.08838834765f:1.f);
    v[row*4096+head*128+t]=conv[row*8192+4096+head*128+t];
    if(!t) {
        float d=f(ab[row*64+head])+f(bias[head]);
        decay[row*32+head]=expf(-expf(f(log_a[head]))*(d>20?d:log1pf(expf(d))));
        beta[row*32+head]=sigmoid(f(ab[row*64+32+head]));
    }
}
__global__ void finish_scan(const float* o,const B* z,const B* w,B* out) {
    int i=blockIdx.x*128+threadIdx.x;
    float a=o[i],inv=rsqrtf(reduce(a*a)/128+1.e-6f);
    out[i]=b(a*inv*f(w[threadIdx.x])*sigmoid(f(z[i/4096*12288+8192+i%4096])));
}
inline void recurrent(Math& op,const Layer& l,const Step* step,float* history,float* state,
                      const B* x,B* y,int m) {
    Mark mark(op.scratch);
    auto z=op.proj(x,l.get("ssm_inz"),m);
    auto ab=op.proj(x,l.get("ssm_ab"),m);
    auto data=op.scratch.take<float>((m+3)*8192);
    auto conv=op.scratch.take<float>(m*8192);
    save_history<1><<<3*32,256,0,op.s>>>(data,history,step,m,true);
    scan_input<<<m*32,256,0,op.s>>>(z,data+3*8192);
    conv4<<<m*32,256,0,op.s>>>(data,l.get("ssm_conv1d").data,conv,1);
    save_history<1><<<3*32,256,0,op.s>>>(data,history,step,m,false);
    auto q=op.scratch.take<float>(m*4096);
    auto v=op.scratch.take<float>(m*4096);
    auto d=op.scratch.take<float>(m*32);
    auto beta=op.scratch.take<float>(m*32);
    auto out=op.scratch.take<float>(m*4096);
    auto result=op.scratch.take<B>(m*4096);
    prepare_scan<<<dim3(32,m),128,0,op.s>>>(conv,ab,l.get("ssm_a_log").data,
        l.get("ssm_dt.bias").data,q,v,d,beta);
    check(rcptc_gdn(q,v,d,beta,state,out,m,op.s));
    finish_scan<<<m*32,128,0,op.s>>>(out,z,l.get("ssm_norm").data,result);
    op.linear(result,l.get("ssm_out"),y,m);
}
}
