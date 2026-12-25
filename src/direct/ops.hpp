// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "runtime.hpp"
#include "kernel_registry.hpp"
#include <type_traits>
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
// Verify several positions in parallel with one read of each BF16 weight.
// Keep the exact single-token accumulation and wave reduction order.
template<int Rows>
__device__ inline void dot_rows(const B* x,Matrix w,B* y,int pitch,int j) {
    float sum[Rows]{};
    for(int i=8*(threadIdx.x%32);i<w.k;i+=256) {
        Vec weight=*reinterpret_cast<const Vec*>(w.data+size_t(j)*w.k+i);
#pragma unroll
        for(int r=0;r<Rows;r++) {
            Vec a=*reinterpret_cast<const Vec*>(x+r*w.k+i);
#pragma unroll
            for(int d=0;d<8;d++) sum[r]=fmaf(f(a[d]),f(weight[d]),sum[r]);
        }
    }
#pragma unroll
    for(int r=0;r<Rows;r++) {
        float val=wave_sum(sum[r]);
        if(threadIdx.x%32==0) y[r*(pitch?pitch:w.n)+j]=b(val);
    }
}
template<int Rows>
__global__ void verify_mv(const B* x,Matrix w,B* y,int pitch=0) {
    int j=blockIdx.x*8+threadIdx.x/32;
    if(j<w.n) dot_rows<Rows>(x,w,y,pitch,j);
}

// One wave computes an 8x4 tile. Reuse each activation vector across
// four output channels and each BF16 weight vector across all eight rows.
// The lane's K sequence and final wave tree match gemv exactly.
__device__ inline void quad_dot8(const B* x,Matrix w,B* y,int base) {
    int lane=threadIdx.x%32;
    float sum[8][4]{};
#pragma unroll 1
    for(int i=8*lane;i<w.k;i+=256) {
        Vec weights[4];
#pragma unroll
        for(int j=0;j<4;j++) weights[j]=*reinterpret_cast<const Vec*>(w.data+size_t(base+j)*w.k+i);
#pragma unroll
        for(int r=0;r<8;r++) {
            auto a=*reinterpret_cast<const Vec*>(x+r*w.k+i);
#pragma unroll
            for(int k=0;k<8;k++) {
                float v=f(a[k]);
#pragma unroll
                for(int j=0;j<4;j++) sum[r][j]=fmaf(v,f(weights[j][k]),sum[r][j]);
            }
        }
    }
#pragma unroll
    for(int r=0;r<8;r++) {
        using Four=B __attribute__((ext_vector_type(4)));
        Four out{};
#pragma unroll
        for(int j=0;j<4;j++) out[j]=b(wave_sum(sum[r][j]));
        if(!lane) *reinterpret_cast<Four*>(y+r*w.n+base)=out;
    }
}
__global__ void quad_mv8(const B* x,Matrix w,B* y) {
    quad_dot8(x,w,y,blockIdx.x*16+(threadIdx.x/32)*4);
}
__global__ void quad_gdn8(const B* x,Matrix inz,Matrix ab,B* z,B* gates) {
    int j=blockIdx.x*16+(threadIdx.x/32)*4;
    if(j<ab.n) quad_dot8(x,ab,gates,j);
    else quad_dot8(x,inz,z,j-ab.n);
}

// The short verifier uses the same widths across GDN, QSA and HC.
// Keep the unrolled inner loop specialized without padding a short tail.
template<class F> inline void short_rows(int rows,F launch) {
    switch(rows) {
        case 1: launch(std::integral_constant<int,1>{});break;
        case 2: launch(std::integral_constant<int,2>{});break;
        case 3: launch(std::integral_constant<int,3>{});break;
        case 4: launch(std::integral_constant<int,4>{});break;
        case 6: launch(std::integral_constant<int,6>{});break;
        case 8: launch(std::integral_constant<int,8>{});break;
        default: throw std::runtime_error("invalid short projection width");
    }
}

// Two adjacent output channels share the same activation load and BF16
// conversion. Preserve the reference lane assignment and sequence of FMAs.
template<int Rows,int K,bool Gated=false>
__device__ inline void dot_pair(const B* x,Matrix w,B* y,int j) {
    float first[Rows]{},second[Rows]{};
    int lane=threadIdx.x%32;
    auto weights=w.data+size_t(j)*K;
#pragma unroll 2
    for(int i=8*lane;i<K;i+=256) {
        Vec a=*reinterpret_cast<const Vec*>(weights+i);
        Vec b2=*reinterpret_cast<const Vec*>(weights+(Gated?512:1)*K+i);
#pragma unroll
        for(int r=0;r<Rows;r++) {
            Vec v=*reinterpret_cast<const Vec*>(x+r*K+i);
#pragma unroll
            for(int k=0;k<8;k++) {
                float value=f(v[k]);
                first[r]=fmaf(value,f(a[k]),first[r]);
                second[r]=fmaf(value,f(b2[k]),second[r]);
            }
        }
    }
#pragma unroll
    for(int r=0;r<Rows;r++) {
        auto a=b(wave_sum(first[r])),c=b(wave_sum(second[r]));
        if(!lane) {
            if constexpr(Gated) y[r*512+j]=b(roundb(silu(f(a)))*f(c));
            else {
                y[r*w.n+j]=a;
                y[r*w.n+j+1]=c;
            }
        }
    }
}
template<int Rows>
__global__ void paired_output(const B* x,Matrix out,B* y) {
    dot_pair<Rows,4096>(x,out,y,blockIdx.x*8+(threadIdx.x/32)*2);
}
template<int Rows>
__global__ void paired_gdn(const B* x,Matrix inz,Matrix ab,B* z,B* gates) {
    int j=blockIdx.x*8+(threadIdx.x/32)*2;
    if(j<ab.n) dot_pair<Rows,2048>(x,ab,gates,j);
    else dot_pair<Rows,2048>(x,inz,z,j-ab.n);
}

// The 64 gate rows have the same reduction width as the 12288 input
// rows. Schedule them in one grid without repacking either matrix.
template<int Rows>
__global__ void gdn_project(const B* x,Matrix inz,Matrix ab,B* z,B* gates) {
    int j=blockIdx.x*8+threadIdx.x/32;
    if(j<ab.n) dot_rows<Rows>(x,ab,gates,0,j);
    else dot_rows<Rows>(x,inz,z,0,j-ab.n);
}

// Symmetric, per-output weight scales and per-token activation scales.
// The longest dot is 8192 * 127^2, well within an int32 accumulator.
__global__ void quantize_rows(const B* x,I* out,float* scales,int k) {
    int r=blockIdx.x;
    x+=size_t(r)*k;
    out+=size_t(r)*k;
    float peak=0;
    for(int i=threadIdx.x;i<k;i+=256) peak=fmaxf(peak,fabsf(f(x[i])));
    float scale=reduce<true>(peak)/127.f;
    if(!threadIdx.x) scales[r]=scale;
    float inv=scale>0?1.f/scale:0.f;
    for(int i=threadIdx.x;i<k;i+=256)
        out[i]=I(fminf(127.f,fmaxf(-127.f,nearbyintf(f(x[i])*inv))));
}
template<int Rows>
__global__ void dense_i8(Matrix w,B* y,const I* values=nullptr,const float* scales=nullptr) {
    if(!values) {
        values=w.workspace->values;
        scales=w.workspace->scale;
    }
    int j=blockIdx.x*8+threadIdx.x/32,lane=threadIdx.x%32;
    if(j>=w.n) return;
    int acc[Rows]{};
    for(int i=lane*4;i<w.k;i+=128) {
        int a=*reinterpret_cast<const int*>(w.packed+size_t(j)*w.k+i);
#pragma unroll
        for(int r=0;r<Rows;r++) {
            int v=*reinterpret_cast<const int*>(values+r*w.k+i);
            acc[r]=__builtin_amdgcn_sudot4(true,a,true,v,acc[r],false);
        }
    }
#pragma unroll
    for(int r=0;r<Rows;r++) {
        for(int d=16;d;d/=2) acc[r]+=__shfl_xor(acc[r],d,32);
        if(!lane) y[r*w.n+j]=b(float(acc[r])*w.scale[j]*scales[r]);
    }
}
inline void linear_i8(hipStream_t stream,const B* x,Matrix w,B* y,int m) {
    require(m>=1 && m<=4,"invalid int8 batch");
    quantize_rows<<<m,256,0,stream>>>(x,w.workspace->values,w.workspace->scale,w.k);
    int grid=(w.n+7)/8;
    switch(m) {
        case 1: dense_i8<1><<<grid,256,0,stream>>>(w,y);break;
        case 2: dense_i8<2><<<grid,256,0,stream>>>(w,y);break;
        case 3: dense_i8<3><<<grid,256,0,stream>>>(w,y);break;
        case 4: dense_i8<4><<<grid,256,0,stream>>>(w,y);break;
    }
}

struct Math {
    KernelRegistry registry=KernelRegistry::environment();
    bool strict=false;
    bool local_norm=enabled("RCPTC_LOCAL_NORM");
    bool shared_fuse=enabled("RCPTC_SHARED_FUSE");
    bool quad8=enabled("RCPTC_DENSE_QUAD8");
    bool dense_pair=enabled("RCPTC_DENSE_PAIR");
    bool page_scores=enabled("RCPTC_QSA_TILE");
    bool wave_select=enabled("RCPTC_QSA_WAVES");
    bool qsa_project=enabled("RCPTC_QSA_PROJECT");
    bool hc_wave=enabled("RCPTC_HC_WAVE");
    bool hc_prefill_i8=enabled("RCPTC_HC_PREFILL_I8");
    bool short_projection(int rows) const {
        return rows==1 || (strict && (rows<=4 || rows==6 || rows==8));
    }
    bool fuse_hc=enabled("RCPTC_HC_JOIN");
    bool wide=enabled("RCPTC_WIDE_VERIFY");
    I* temp_weights=nullptr;
    rocblas_handle handle{};
    hipStream_t s;
    Arena& scratch;
    Math(hipStream_t stream,Arena& temp):s(stream),scratch(temp) {
        blas(rocblas_create_handle(&handle));
        blas(rocblas_set_stream(handle,s));
    }
    ~Math() {(void)rocblas_destroy_handle(handle);}
    void linear(const B* x,Matrix w,B* y,int rows) {
        if(strict && rows==8 && !w.packed) {
            if(quad8 && !(w.n%16) && !(w.k%256))
                quad_mv8<<<w.n/16,128,0,s>>>(x,w,y);
            else verify_mv<8><<<(w.n+7)/8,256,0,s>>>(x,w,y);
        } else if(strict && rows==6 && !w.packed) {
            verify_mv<6><<<(w.n+7)/8,256,0,s>>>(x,w,y);
        } else if(strict && rows>4) {
            linear(x,w,y,4);
            linear(x+4*w.k,w,y+4*w.n,rows-4);
        } else if(w.packed && (rows==1 || (strict && rows<=4))) {
            linear_i8(s,x,w,y,rows);
        } else if(rows==1) {
            gemv<<<(w.n+7)/8,256,0,s>>>(x,w,y);
        } else if(strict && rows<=4) {
            int blocks=(w.n+7)/8;
            if(rows==2) verify_mv<2><<<blocks,256,0,s>>>(x,w,y);
            if(rows==3) verify_mv<3><<<blocks,256,0,s>>>(x,w,y);
            if(rows==4) verify_mv<4><<<blocks,256,0,s>>>(x,w,y);
        } else {
            float one=1,zero=0;
            constexpr auto type=rocblas_datatype_bf16_r;
            blas(rocblas_gemm_ex(handle,rocblas_operation_transpose,rocblas_operation_none,
                w.n,rows,w.k,&one,w.data,type,w.k,x,type,w.k,&zero,y,type,w.n,
                y,type,w.n,rocblas_datatype_f32_r,rocblas_gemm_algo_standard,0,0));
        }
    }
    void output_projection(const B* x,Matrix w,B* y,int rows) {
        if(!dense_pair || !short_projection(rows) || w.packed || w.k!=4096 || w.n%8)
            return linear(x,w,y,rows);
        short_rows(rows,[&](auto size) {
            paired_output<decltype(size)::value><<<w.n/8,128,0,s>>>(x,w,y);
        });
        check(hipGetLastError());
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
// Each CTA handles one 2048-channel residual lane. Round the new
// residual to BF16 before the RMS reduction, as in the standalone kernels.
template<bool Cache=false>
__global__ void norm_hc(const B* h,const B* w,B* flat,float* z,
                        B* updated=nullptr,const B* gates=nullptr,const B* value=nullptr) {
    int base=blockIdx.x*2048;
    float sum=0,values[8];
#pragma unroll
    for(int j=0;j<8;j++) {
        int i=j*256+threadIdx.x;
        float v=f(h[base+i]);
        if(updated) {
            float weight=2*sigmoid(roundb(f(gates[blockIdx.x])/4));
            B r=b(v+weight*f(value[(blockIdx.x/4)*2048+i]));
            updated[base+i]=r;
            v=f(r);
        }
        if constexpr(Cache) values[j]=v;
        sum+=v*v;
    }
    float inv=rsqrtf(reduce(sum)/2048+1.e-6f);
#pragma unroll
    for(int j=0;j<8;j++) {
        int i=j*256+threadIdx.x;
        float input=Cache?values[j]:f(h[base+i]);
        float v=input*inv*(1+f(w[(base+i)%8192]));
        z[base+i]=v;
        flat[base+i]=b(v);
    }
}
// A token needs four independent RMS reductions but only one activation
// scale. Keep all rounded inputs in registers until that scale is known.
__global__ void hc_norm_pack(const B* h,const B* w,B* flat,float* z,I* packed,float* scales,
                             B* updated,const B* gates,const B* value) {
    int r=blockIdx.x,t=threadIdx.x;
    B rounded[32];
    float peak=0;
#pragma unroll
    for(int stream=0;stream<4;stream++) {
        int base=r*8192+stream*2048;
        float a[8],sum=0;
        float weight=updated?2*sigmoid(roundb(f(gates[r*4+stream])/4)):0.f;
#pragma unroll
        for(int j=0;j<8;j++) {
            int i=t+j*256;
            B v=h[base+i];
            if(updated) {
                v=b(f(v)+weight*f(value[r*2048+i]));
                updated[base+i]=v;
            }
            a[j]=f(v);
            sum+=a[j]*a[j];
        }
        float inv=rsqrtf(reduce(sum)/2048+1.e-6f);
#pragma unroll
        for(int j=0;j<8;j++) {
            int i=t+j*256;
            float v=a[j]*inv*(1+f(w[stream*2048+i]));
            z[base+i]=v;
            B q=b(v);
            if(flat) flat[base+i]=q;
            rounded[stream*8+j]=q;
            peak=fmaxf(peak,fabsf(f(q)));
        }
    }
    float scale=reduce<true>(peak)/127.f;
    if(!t) scales[r]=scale;
    float inv=scale>0?1.f/scale:0.f;
#pragma unroll
    for(int i=0;i<32;i++)
        packed[r*8192+t+i*256]=I(fminf(127.f,fmaxf(-127.f,nearbyintf(f(rounded[i])*inv))));
}
// HC down has a fixed 8192 x 256 projection and one scale per output.
// Accumulate the entire dot in signed INT32 before applying either scale.
__global__ void hc_packed_mm(Matrix w,const I* x,const float* xs,B* y,int rows) {
    using namespace rcptc_device;
    int lane=threadIdx.x%32,row=blockIdx.y*16+frag_c(lane);
    int col=blockIdx.x*64+(threadIdx.x/32)*16;
    auto a=reinterpret_cast<const i2v*>(x)+min(row,rows-1)*1024;
    auto weights=reinterpret_cast<const i2v*>(w.packed)+(col+frag_c(lane))*1024;
    f8v acc{};
#pragma unroll 4
    for(int j=0;j<1024;j+=2) {
        int i=j+lane/16;
        acc=mma_i8(weights[i],a[i],acc);
    }
    i8v ints=__builtin_bit_cast(i8v,acc);
    if(row<rows) for(int j=0;j<8;j++) {
        int c=col+acc_row(lane,j);
        y[row*256+c]=b(float(ints[j])*w.scale[c]*xs[row]);
    }
}
// Both HC projections read the same 8192 normalized channels. One block
// handles the four injection gates. The other 64 blocks compute the 256
// hidden channels, preserving the two BF16 roundings before SiLU.
template<int Rows>
__global__ void hc_project(const B* x,const B* down,const B* inject,B* hidden,B* gates) {
    int lane=threadIdx.x%32;
    int output=blockIdx.x*(blockDim.x/32)+threadIdx.x/32;
    bool gate=output<4;
    int j=gate?output:output-4;
    auto w=(gate?inject:down)+j*8192;
    float acc[Rows]{};
#pragma unroll 8
    for(int i=8*lane;i<8192;i+=256) {
        Vec weight=*reinterpret_cast<const Vec*>(w+i);
#pragma unroll
        for(int r=0;r<Rows;r++) {
            Vec a=*reinterpret_cast<const Vec*>(x+r*8192+i);
#pragma unroll
            for(int d=0;d<8;d++) acc[r]=fmaf(f(a[d]),f(weight[d]),acc[r]);
        }
    }
#pragma unroll
    for(int r=0;r<Rows;r++) {
        B v=b(wave_sum(acc[r]));
        if(!lane) {
            if(gate) gates[r*4+j]=v;
            else hidden[r*256+j]=b(silu(roundb(f(v)/4)));
        }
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
// A wave owns the four up-projection rows for one output channel.
// Keep the BF16 rounding point of the original GEMV before the sigmoid.
template<int Rows>
__global__ void hc_finish(const B* hidden,const B* up,const float* z,B* x) {
    const int lane=threadIdx.x%32,j=blockIdx.x*8+threadIdx.x/32;
    Vec input[Rows];
    float sum[Rows]{};
    for(int r=0;r<Rows;r++)
        input[r]=*reinterpret_cast<const Vec*>(hidden+r*256+lane*8);
#pragma unroll
    for(int part=0;part<4;part++) {
        int k=part*2048+j;
        Vec w=*reinterpret_cast<const Vec*>(up+k*256+lane*8);
#pragma unroll
        for(int r=0;r<Rows;r++) {
            float v=0;
#pragma unroll
            for(int i=0;i<8;i++) v=fmaf(f(input[r][i]),f(w[i]),v);
            float gate=roundb(wave_sum(v));
            if(!lane) sum[r]+=sigmoid(gate)*z[r*8192+k];
        }
    }
    if(!lane) for(int r=0;r<Rows;r++) x[r*2048+j]=b(sum[r]/4);
}
// Compute the four independent HC up rows on separate waves. Only
// rounded gates enter LDS. The sum still follows residual lane order.
template<int Rows>
__global__ void hc_parallel(const B* hidden,const B* up,const float* z,B* x) {
    int wave=threadIdx.x/32,lane=threadIdx.x%32;
    int j=blockIdx.x*2+wave/4,part=wave%4;
    int k=part*2048+j;
    Vec weight=*reinterpret_cast<const Vec*>(up+k*256+lane*8);
    __shared__ float gates[8][Rows];
#pragma unroll
    for(int r=0;r<Rows;r++) {
        Vec v=*reinterpret_cast<const Vec*>(hidden+r*256+lane*8);
        float a=0;
#pragma unroll
        for(int i=0;i<8;i++) a=fmaf(f(v[i]),f(weight[i]),a);
        a=sigmoid(roundb(wave_sum(a)));
        if(!lane) gates[wave][r]=a;
    }
    __syncthreads();
    if(threadIdx.x<2*Rows) {
        int r=threadIdx.x/2,ch=threadIdx.x%2,col=blockIdx.x*2+ch;
        float sum=0;
#pragma unroll
        for(int i=0;i<4;i++) sum+=gates[4*ch+i][r]*z[r*8192+i*2048+col];
        x[r*2048+col]=b(sum/4);
    }
}
inline void hc(Math& op,const Layer& l,const std::string& p,const B* h,B* x,B* g,int m,
               B* updated=nullptr,const B* value=nullptr) {
    Mark mark(op.scratch);
    auto down=l.get(p+"hc_down");
    // Keep prefill precision independent of fusion. The split and fused
    // W8 variants share the same INT32 projection and BF16 boundary.
    bool int8=down.packed && (op.strict || m==1 || op.hc_prefill_i8);
    bool pack=int8 && op.registry.pack_hc(m,op.strict);
    bool prefill=int8 && m>1 && !op.strict;
    auto flat=(pack && !g)?nullptr:op.scratch.take<B>(m*8192);
    auto z=op.scratch.take<float>(m*8192);
    auto norm=l.get(p+"hc_norm").data;
    auto values=(pack || prefill)?op.scratch.take<I>(m*8192):nullptr;
    auto scales=(pack || prefill)?op.scratch.take<float>(m):nullptr;
    if(pack) hc_norm_pack<<<m,256,0,op.s>>>(h,norm,flat,z,values,scales,updated,g,value);
    else if(op.local_norm || op.registry.hc(m))
        norm_hc<true><<<m*4,256,0,op.s>>>(h,norm,flat,z,updated,g,value);
    else norm_hc<<<m*4,256,0,op.s>>>(h,norm,flat,z,updated,g,value);
    auto hidden=op.scratch.take<B>(m*256);
    bool fused=g && !down.packed && (m==1 || (op.strict && (m<=4 || m==6 || m==8)));
    if(fused) {
        auto inject=l.get(p+"hc_inject");
        short_rows(m,[&](auto size) {
            // More independent blocks for the long, narrow HC down matrix.
            int threads=op.hc_wave?32:128;
            hc_project<decltype(size)::value><<<260*32/threads,threads,0,op.s>>>(
                flat,down.data,inject.data,hidden,g);
        });
    } else {
        if(pack && (m==1 || op.strict)) {
            short_rows(m,[&](auto size) {
                dense_i8<decltype(size)::value><<<32,256,0,op.s>>>(down,hidden,values,scales);
            });
        } else if(prefill) {
            if(!pack) quantize_rows<<<m,256,0,op.s>>>(flat,values,scales,8192);
            hc_packed_mm<<<dim3(4,(m+15)/16),128,0,op.s>>>(down,values,scales,hidden,m);
        } else op.linear(flat,down,hidden,m);
        silu_quarter<<<m,256,0,op.s>>>(hidden);
    }
    auto up=l.get(p+"hc_up");
    if(fused) {
        short_rows(m,[&](auto size) {
            constexpr int rows=decltype(size)::value;
            if(op.hc_wave) hc_parallel<rows><<<1024,256,0,op.s>>>(hidden,up.data,z,x);
            else hc_finish<rows><<<256,256,0,op.s>>>(hidden,up.data,z,x);
        });
    } else {
        auto mix=op.proj(hidden,up,m);
        collapse<<<m*8,256,0,op.s>>>(z,mix,x);
    }
    if(g && !fused) op.linear(flat,l.get(p+"hc_inject"),g,m);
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
                         const B* nwv,float* value,float* normed,float* appended=nullptr) {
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
    for(int j=threadIdx.x;j<2048;j+=256) {
        float next=value[base+j]*inv*(1+f(nwv[wo+j]));
        normed[base+j]=next;
        if(appended) appended[base+j]=next;
    }
}
__global__ void ple_residual(B* h,const float* value,const float* activated) {
    int i=blockIdx.x*256+threadIdx.x;
    h[i]=b(f(h[i])+value[i]+activated[i]);
}
// An uncommitted verification block may be cut after any row. The
// persistent states are read-only until the accepted prefix is known.
constexpr int scan_size=32*128*128;
constexpr int conv_size=3*8192;
constexpr int ple_size=9*8192;
// One key per pair of V heads, one scalar update per state row and
// one decay per V head. Split ranks use the same fixed layer stride.
constexpr int update_size=16*128+32*128+32;
struct Trial {
    float *gdn,*conv,*ple;
    bool replay=false;
    // Compact trials log only the new BF16 convolution inputs and the
    // new FP32 PLE rows. No rejected prefix changes the live history.
    B* appended=nullptr;
};
template<int Stride>
__global__ void trial_history(const float* data,float* versions) {
    int i=blockIdx.x*256+threadIdx.x;
    versions[blockIdx.y*Stride+i]=data[(blockIdx.y+1)*8192+i];
}
template<int H=32,bool Log=false>
__global__ void trial_scan(const float* qk,const float* v,const float* decay,const float* beta,
                           const float* state,float* out,int steps,float* versions) {
    int lane=threadIdx.x%32,row=blockIdx.x*4+threadIdx.x/32,h=row/128;
    float a[4];
    for(int j=0;j<4;j++) a[j]=state[row*128+j*32+lane];
    for(int t=0;t<steps;t++) {
        auto q=qk+t*(H*128)+(h/2)*128+lane;
        float dot=0;
        for(int j=0;j<4;j++) {
            a[j]*=decay[t*H+h];
            dot+=a[j]*q[H*64+j*32];
        }
        float delta=beta[t*H+h]*(v[t*(H*128)+row]-wave_sum(dot));
        if constexpr(Log) {
            auto log=versions+t*30*update_size;
            // Exactly one wave per key and one writer per scalar.
            if(!(row%256)) for(int j=0;j<4;j++)
                log[(h/2)*128+j*32+lane]=q[H*64+j*32];
            if(!lane) {
                log[2048+row]=delta;
                if(!(row%128)) log[6144+h]=decay[t*H+h];
            }
        }
        float value=0;
        for(int j=0;j<4;j++) {
            a[j]+=delta*q[H*64+j*32];
            value+=a[j]*q[j*32];
            if constexpr(!Log) versions[t*30*scan_size+row*128+j*32+lane]=a[j];
        }
        value=wave_sum(value);
        if(!lane) out[t*(H*128)+row]=value;
    }
}
// Replay the accepted prefix in exactly the order used by trial_scan.
// No attention values, queries, reductions or rejected rows are needed.
__device__ inline void replay_row(float* state,const float* log,int keep) {
    int layer=blockIdx.y,row=blockIdx.x*4+threadIdx.x/32,h=row/128;
    int c=threadIdx.x%32;
    state+=layer*scan_size+row*128+c;
    log+=layer*update_size;
    float a[4];
    for(int j=0;j<4;j++) a[j]=state[j*32];
    for(int t=0;t<keep;t++) {
        const float* u=log+t*30*update_size;
        const float decay=u[6144+h],delta=u[2048+row];
        for(int j=0;j<4;j++) {
            a[j]*=decay;
            a[j]+=delta*u[h/2*128+c+j*32];
        }
    }
    for(int j=0;j<4;j++) state[j*32]=a[j];
}
__global__ void apply_updates(float* state,const float* log,int keep) {
    replay_row(state,log,keep);
}

// One thread owns a complete history channel. Forward traversal reads
// each old entry before its overwrite, including keep < history length.
// Spare blocks commit convolution and PLE together with the recurrent scan.
template<int Heads>
__global__ void replay_prefix(float* state,float* conv,float* ple,Trial trial,int keep) {
    if(blockIdx.x<Heads*32) {
        replay_row(state,trial.gdn,keep);
        return;
    }
    int c=(blockIdx.x-Heads*32)*128+threadIdx.x,layer=blockIdx.y;
    constexpr int width=Heads*256;
    if(c<width) {
        auto h=conv+layer*conv_size+c;
        auto z=trial.appended+layer*8192+c;
#pragma unroll
        for(int j=0;j<3;j++) {
            int row=keep+j;
            h[j*width]=row<3?h[row*width]:f(z[(row-3)*30*8192]);
        }
    }
    if(ple && layer==0) {
#pragma unroll
        for(int j=0;j<9;j++) {
            int row=keep+j;
            ple[j*8192+c]=row<9?ple[row*8192+c]:trial.ple[(row-9)*8192+c];
        }
    }
}
inline void commit_prefix(hipStream_t s,float* state,float* conv,float* ple,Trial trial,int keep,int heads) {
    require(trial.replay && trial.appended && keep>=1 && keep<=8,"invalid compact prefix");
    if(heads==32) replay_prefix<32><<<dim3(1088,30),128,0,s>>>(state,conv,ple,trial,keep);
    else replay_prefix<16><<<dim3(576,30),128,0,s>>>(state,conv,ple,trial,keep);
    check(hipGetLastError());
}
inline void commit_updates(hipStream_t stream,float* state,const Trial& log,int keep,int heads) {
    apply_updates<<<dim3(heads*32,30),128,0,stream>>>(state,log.gdn,keep);
    check(hipGetLastError());
}
struct PleProjection {
    const Layer* layer=nullptr;
    const B* features=nullptr;
    B* key=nullptr;
    B* value=nullptr;
    void project(Math& op,int rows) const {
        op.linear(features,layer->get("ple_key"),key,rows);
        op.linear(features,layer->get("ple_value"),value,rows);
    }
};
inline void ple(Math& op,const Layer& l,const Step* step,float* state,const B* features,B* h,int m,
                const Trial* trial=nullptr,const PleProjection* prepared=nullptr) {
    Mark mark(op.scratch);
    auto key=prepared?prepared->key:op.proj(features,l.get("ple_key"),m);
    auto val=prepared?prepared->value:op.proj(features,l.get("ple_value"),m);
    auto value=op.scratch.take<float>(m*8192);
    auto input=op.scratch.take<float>((m+9)*8192);
    auto out=op.scratch.take<float>(m*8192);
    save_history<3><<<9*32,256,0,op.s>>>(input,state,step,m,true);
    ple_gate<<<m*4,256,0,op.s>>>(h,key,val,l.get("ple_norm_key").data,l.get("ple_norm_query").data,
        l.get("ple_norm_conv").data,value,input+9*8192,trial && trial->appended?trial->ple:nullptr);
    conv4<<<m*32,256,0,op.s>>>(input,l.get("ple_conv").data,out,3);
    if(!trial) save_history<3><<<9*32,256,0,op.s>>>(input,state,step,m,false);
    else if(!trial->appended) trial_history<ple_size><<<dim3(9*32,m),256,0,op.s>>>(input,trial->ple);
    ple_residual<<<m*32,256,0,op.s>>>(h,value,out);
}
// Each lane owns one convolution channel and its three history values.
// The short path advances the window in registers. Verification publishes
// every possible prefix to the trial buffer, leaving the live slot intact.
// Longer prompts split across rows and commit the tail after all reads.
template<bool Short,int H=32>
__global__ void gdn_inputs(const Step* step,float* history,const B* z,const B* ab,
                           const B* kernel,const B* log_a,const B* bias,int m,
                           float* qk,float* v,float* decay,float* beta,float* versions,B* appended=nullptr) {
    int head=blockIdx.x,t=threadIdx.x,c=head*128+t;
    int start=blockIdx.y;
    float* old=history+(step?step->slot:0)*conv_size+c;
    float h[3];
#pragma unroll
    for(int j=0;j<3;j++) {
        int pos=start+j-3;
        h[j]=pos<0?old[(pos+3)*(H*256)]:f(z[pos*(H*384)+c]);
    }
    const B* w=kernel+c*4;
    for(int r=start;r<(Short?m:start+1);r++) {
        float current=f(z[r*(H*384)+c]),a=0;
#pragma unroll
        for(int j=0;j<3;j++) a+=h[j]*f(w[j]);
        a=silu(a+current*f(w[3]));
        if(head<H) {
            float norm=rsqrtf(reduce(a*a)+1.e-6f);
            qk[r*(H*128)+c]=a*norm*(head<H/2?0.08838834765f:1.f);
            if(!t) {
                float d=f(ab[r*64+head])+f(bias[head]);
                decay[r*H+head]=expf(-expf(f(log_a[head]))*(d>20?d:log1pf(expf(d))));
                beta[r*H+head]=sigmoid(f(ab[r*64+32+head]));
            }
        } else v[r*(H*128)+c-(H*128)]=a;
        if constexpr(Short) {
            h[0]=h[1];h[1]=h[2];h[2]=current;
            if(appended) appended[r*30*8192+c]=z[r*(H*384)+c];
            else if(versions) {
                float* dst=versions+r*30*conv_size+c;
                for(int j=0;j<3;j++) dst[j*(H*256)]=h[j];
            }
        }
    }
    if constexpr(Short) {
        if(!versions && !appended) for(int j=0;j<3;j++) old[j*(H*256)]=h[j];
    }
}
template<int H=32>
__global__ void gdn_tail(const Step* step,float* history,const B* z,int m) {
    int i=blockIdx.x*256+threadIdx.x;
    history[(step?step->slot:0)*conv_size+i]=f(z[(m-3+i/(H*256))*(H*384)+i%(H*256)]);
}
template<int H=32>
__global__ void finish_scan(const float* o,const B* z,const B* w,B* out) {
    int i=blockIdx.x*128+threadIdx.x;
    float a=o[i],inv=rsqrtf(reduce(a*a)/128+1.e-6f);
    out[i]=b(a*inv*f(w[threadIdx.x])*sigmoid(f(z[i/(H*128)*(H*384)+(H*256)+i%(H*128)])));
}
template<int H=32>
inline void recurrent(Math& op,const Layer& l,const Step* step,float* history,float* state,
                      const B* x,B* y,int m,const Trial* trial=nullptr,int layer=0) {
    Mark mark(op.scratch);
    auto inz=l.get("ssm_inz"),gate=l.get("ssm_ab");
    auto z=op.scratch.take<B>(m*inz.n);
    auto ab=op.scratch.take<B>(m*gate.n);
    if(!inz.packed && op.short_projection(m)) {
        int blocks=(inz.n+gate.n)/8;
        short_rows(m,[&](auto size) {
            constexpr int rows=decltype(size)::value;
            if(rows==8 && op.quad8 && !(inz.n%16) && !(gate.n%16))
                quad_gdn8<<<blocks/2,128,0,op.s>>>(x,inz,gate,z,ab);
            else if(op.dense_pair) paired_gdn<rows><<<blocks,128,0,op.s>>>(x,inz,gate,z,ab);
            else gdn_project<rows><<<blocks,256,0,op.s>>>(x,inz,gate,z,ab);
        });
    } else {
        op.linear(x,inz,z,m);
        op.linear(x,gate,ab,m);
    }
    auto q=op.scratch.take<float>(m*(H*128));
    auto v=op.scratch.take<float>(m*(H*128));
    auto d=op.scratch.take<float>(m*H);
    auto beta=op.scratch.take<float>(m*H);
    auto out=op.scratch.take<float>(m*(H*128));
    auto result=H==16?y:op.scratch.take<B>(m*(H*128));
    auto w=l.get("ssm_conv1d").data,log_a=l.get("ssm_a_log").data,bias=l.get("ssm_dt.bias").data;
    if(m<=4 || trial) {
        gdn_inputs<true,H><<<2*H,128,0,op.s>>>(step,history,z,ab+l.gate_offset,w,log_a,bias,m,q,v,d,beta,
                                             trial && trial->conv?trial->conv+layer*conv_size:nullptr,
                                             trial && trial->appended?trial->appended+layer*8192:nullptr);
    } else {
        gdn_inputs<false,H><<<dim3(2*H,m),128,0,op.s>>>(step,history,z,ab+l.gate_offset,w,log_a,bias,m,q,v,d,beta,nullptr);
        gdn_tail<H><<<3*H,256,0,op.s>>>(step,history,z,m);
    }
    if(trial && trial->replay)
        trial_scan<H,true><<<H*32,128,0,op.s>>>(q,v,d,beta,state,out,m,trial->gdn+layer*update_size);
    else if(trial) trial_scan<H><<<H*32,128,0,op.s>>>(q,v,d,beta,state,out,m,trial->gdn+layer*scan_size);
    else if constexpr(H==16) check(rcptc_gdn_half(q,v,d,beta,state,out,m,op.s));
    else check(rcptc_gdn(q,v,d,beta,state,out,m,op.s));
    finish_scan<H><<<m*H,128,0,op.s>>>(out,z,l.get("ssm_norm").data,result);
    if constexpr(H==32) op.output_projection(result,l.get("ssm_out"),y,m);
}
}
