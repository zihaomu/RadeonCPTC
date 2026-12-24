// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "ops.hpp"
namespace direct {
constexpr int window=2051;
__device__ inline float sign256(int t) {
    constexpr unsigned mask[]={0xa80e5d37,0xa09eeca0,0x74da0220,0x1e739660,
        0x63a4ec35,0x42061f18,0x392919a2,0xb850ed2e};
    return (mask[t/32]>>(t%32))&1?-1.f:1.f;
}
// Qwen4 partial Neox rotary, shared by K, Q and the sparse indexer.
template<int N>
__device__ float norm_rope(float x,const B* w,int pos,bool bf_index) {
    __shared__ float tmp[N];
    int t=threadIdx.x;
    float norm=rsqrtf(reduce(x*x)/N+1.e-6f);
    float v=x*norm*(1+f(w[t]));
    if(bf_index) v=roundb(v);
    tmp[t]=v;
    __syncthreads();
    if(t<64) {
        float angle=pos*powf(10000000.f,-float(t%32)/32.f);
        v=v*cosf(angle)+(t<32?-1.f:1.f)*tmp[t^32]*sinf(angle);
    }
    return v;
}
__device__ inline int quant4(float v,float scale) {
    return max(-8,min(7,int(floorf(scale>0?v*(1.f/scale):0.f))));
}
__global__ void kv_append(KV cache,const B* qg,const B* k,const B* v,
                          const B* qnorm,const B* knorm,B* query) {
    int head=blockIdx.x,r=blockIdx.y,t=threadIdx.x,pos=cache.step->pos+r;
    bool is_q=head<16;
    float x;
    if(is_q) x=norm_rope<256>(f(qg[r*8192+head*512+t]),qnorm,pos,false);
    else if(head<18) x=roundb(norm_rope<256>(f(k[r*512+(head-16)*256+t]),knorm,pos,false));
    else x=f(v[r*512+(head-18)*256+t]);
    __shared__ float tmp[256];
    float z=fwht<256>(x*sign256(t),tmp)/16;
    if(is_q) {
        query[r*4096+head*256+t]=b(z);
        return;
    }
    float peak=reduce<true>(fabsf(z)),best=INFINITY,chosen=0;
    for(int j=0;j<16;j++) {
        float scale=__half2float(__float2half(fminf(8192.f,peak*((32-j)/240.f))));
        float e=(quant4(z,scale)+0.5f)*scale-z;
        float err=reduce(e*e);
        if(err<best) {best=err;chosen=scale;}
    }
    int code=quant4(z,chosen)&15;
    int other=__shfl_xor(code,1,32);
    auto data=cache.page(pos).kv[pos%page_size][head%2];
    int plane=head>=18;
    if(!(t&1)) data[plane*128+t/2]=U(code|(other<<4));
    if(!t) reinterpret_cast<__half*>(data+256)[plane]=__float2half(chosen);
}
__global__ void index_rows(KV cache,const B* qk,const B* qw,const B* kw,float* queries,bool bf_index) {
    int head=blockIdx.x,r=blockIdx.y,t=threadIdx.x,pos=cache.step->pos+r;
    if(head<4) {
        float v=norm_rope<128>(f(qk[r*640+head*128+t]),qw,pos,bf_index);
        queries[r*512+head*128+t]=bf_index?roundb(v):v;
    } else if(pos%4==3) {
        float sum=0;
        for(int j=0;j<4;j++) {
            int row=r-3+j;
            sum+=f(row<0 ? cache.tail[(cache.step->slot*8+((pos-3+j)&7))*128+t] : qk[row*640+512+t]);
        }
        float v=norm_rope<128>(roundb(sum/4),kw,pos-3,bf_index);
        cache.page(pos).index[(pos%page_size)/4][t]=b(v);
    }
}
__global__ void preserve_tail(KV cache,const B* qk,int m) {
    // Keep enough raw keys to reconstruct a partial group after a
    // speculative suffix (at most three rows) is discarded.
    int r=m-1-int(blockIdx.x),t=threadIdx.x;
    if(r>=0) cache.tail[(cache.step->slot*8+((cache.step->pos+r)&7))*128+t]=qk[r*640+512+t];
}
// A group is visible only after its fourth token. The remaining 0..3 rows
// always participate in attention, even beyond the sparse cutoff.
// Load each paged key as sixteen aligned vectors. During prefill a lane
// reuses the key for eight adjacent queries. Every query keeps its own
// causal cutoff and the same sequence of 128 FP32 multiply-adds per head.
template<int Rows>
__global__ void index_scores(KV cache,const float* __restrict__ query,float* scores,int stride,int rows) {
    int r=blockIdx.y*Rows,group=blockIdx.x*128+threadIdx.x;
    int last=min(r+Rows,rows);
    int end=(cache.step->pos+cache.offset+last)/4;
    if(end<=512 || group>=end) return;
    auto k=reinterpret_cast<const Vec*>(cache.page(group*4).index[group%(page_size/4)]);
    float acc[Rows][4]{};
#pragma unroll 2
    for(int i=0;i<16;i++) {
        Vec chunk=k[i];
#pragma unroll
        for(int a=0;a<Rows;a++) {
            auto q=query+min(r+a,rows-1)*512+i*8;
#pragma unroll
            for(int h=0;h<4;h++)
#pragma unroll
                for(int t=0;t<8;t++) acc[a][h]=fmaf(q[h*128+t],f(chunk[t]),acc[a][h]);
        }
    }
#pragma unroll
    for(int a=0;a<Rows;a++) {
        int count=(cache.step->pos+cache.offset+r+a+1)/4;
        if(r+a<last && count>512 && group<count) {
            auto p=acc[a];
            scores[(r+a)*stride+group]=(fmaxf(p[0],0.f)+fmaxf(p[1],0.f))+(fmaxf(p[2],0.f)+fmaxf(p[3],0.f));
        }
    }
}
// Find the 512th largest nonnegative FP32 score by radix selection. Break
// ties by earliest position and sort only the retained groups.
__global__ void select_blocks(KV cache,const float* scores,int stride,int* ids) {
    int r=blockIdx.x,t=threadIdx.x,visible=cache.step->pos+cache.offset+r+1,n=visible/4;
    if(n<=512) {
        for(int i=t;i<visible;i+=256) ids[r*window+i]=i;
        return;
    }
    scores+=r*stride;
    __shared__ int bins[256],keep[512];
    __shared__ unsigned threshold;
    __shared__ int rank;
    if(!t) {threshold=0;rank=512;}
    __syncthreads();
    unsigned mask=0;
    for(int shift=24;shift>=0;shift-=8) {
        bins[t]=0;
        __syncthreads();
        for(int i=t;i<n;i+=256) {
            unsigned x=__float_as_uint(scores[i]);
            if((x&mask)==threshold) atomicAdd(&bins[(x>>shift)&255],1);
        }
        __syncthreads();
        if(!t) {
            int j=255;
            while(j>0 && rank>bins[j]) rank-=bins[j--];
            threshold|=unsigned(j)<<shift;
        }
        mask|=255u<<shift;
        __syncthreads();
    }
    int lo=n*t/256,hi=n*(t+1)/256,count=0;
    for(int i=lo;i<hi;i++) {
        unsigned v=__float_as_uint(scores[i]);
        count+=int(v>threshold)*65536+int(v==threshold);
    }
    bins[t]=count;
    __syncthreads();
    for(int step=1;step<256;step*=2) {
        int sum=bins[t]+(t>=step?bins[t-step]:0);
        __syncthreads();
        bins[t]=sum;
        __syncthreads();
    }
    int start=bins[t]-count,greater=start>>16,equal=start&65535;
    for(int i=lo;i<hi;i++) {
        unsigned v=__float_as_uint(scores[i]);
        if(v>threshold) keep[greater++]=i;
        else if(v==threshold && equal<rank) keep[512-rank+equal++]=i;
    }
    __syncthreads();
    for(int size=2;size<=512;size*=2) for(int d=size/2;d;d/=2) {
        int a=t/d*(2*d)+t%d,b=a+d;
        int x=keep[a],y=keep[b];
        float u=scores[x],v=scores[y];
        if(((u<v || (u==v && x>y))) != bool(a&size)) {
            keep[a]=y;keep[b]=x;
        }
        __syncthreads();
    }
    for(int i=t;i<2048;i+=256) ids[r*window+i]=keep[i/4]*4+i%4;
    if(t<visible%4) ids[r*window+2048+t]=n*4+t;
}
__device__ inline int length(int visible) {return min(visible/4,512)*4+visible%4;}
__device__ inline float dequant(int code,float scale) {
    return roundb((float((code^8)-8)+0.5f)*scale);
}
// Each i4r K head serves eight query heads. Decode its eight packed
// nibbles once per wave, then keep the original FP32 FMA and wave order
// independently for every query. No changes to the causal ID list.
template<int Heads>
__global__ void attention_scores(KV cache,const int* ids,const B* q,float* logits) {
    static_assert(Heads>0 && 8%Heads==0);
    int r=blockIdx.y,h=blockIdx.z*Heads,j=blockIdx.x*8+threadIdx.x/32,t=threadIdx.x%32;
    if(j>=length(cache.step->pos+cache.offset+r+1)) return;
    int id=ids[r*window+j];
    auto row=cache.page(id).kv[id%page_size][h/8];
    float scale=__half2float(reinterpret_cast<const __half*>(row+256)[0]);
    unsigned bits=reinterpret_cast<const unsigned*>(row)[t];
    Vec query[Heads];
#pragma unroll
    for(int u=0;u<Heads;u++) query[u]=reinterpret_cast<const Vec*>(q)[(r*16+h+u)*32+t];
    float dot[Heads]{};
#pragma unroll
    for(int i=0;i<8;i++) {
        float key=dequant((bits>>(4*i))&15,scale);
#pragma unroll
        for(int u=0;u<Heads;u++) dot[u]=fmaf(f(query[u][i]),key,dot[u]);
    }
#pragma unroll
    for(int u=0;u<Heads;u++) {
        float value=wave_sum(dot[u]);
        if(!t) logits[(r*16+h+u)*window+j]=roundb(value)/16;
    }
}
__global__ void softmax(KV cache,float* logits) {
    logits+=blockIdx.x*window;
    int n=length(cache.step->pos+cache.offset+blockIdx.x/16+1);
    float peak=-INFINITY;
    for(int j=threadIdx.x;j<n;j+=256) peak=fmaxf(peak,logits[j]);
    peak=reduce<true>(peak);
    float sum=0;
    for(int j=threadIdx.x;j<n;j+=256) {
        float v=expf(logits[j]-peak);
        logits[j]=v;
        sum+=v;
    }
    sum=reduce(sum);
    for(int j=threadIdx.x;j<n;j+=256) logits[j]=roundb(logits[j]/sum);
}
constexpr int slices=(window+63)/64;
template<int Heads>
__global__ void attend_values(KV cache,const int* ids,const float* logits,float* partial) {
    int r=blockIdx.y,h=blockIdx.z*Heads,t=threadIdx.x;
    int start=blockIdx.x*64,n=length(cache.step->pos+cache.offset+r+1);
    if(start>=n) return;
    float a[Heads]{},c[Heads]{};
    // Selection always emits complete groups in order, followed by a
    // partial group. Four tokens share the same page, neighboring heads share V.
    for(int j=start;j<min(n,start+64);j+=4) {
        int id=ids[r*window+j];
        auto& page=cache.page(id);
#pragma unroll
        for(int d=0;d<4;d++) if(j+d<n) {
            auto row=page.kv[id%page_size+d][h/8];
            float scale=__half2float(reinterpret_cast<const __half*>(row+256)[1]);
            int v=row[128+t];
            float lo=dequant(v&15,scale),hi=dequant(v>>4,scale);
#pragma unroll
            for(int u=0;u<Heads;u++) {
                float p=logits[(r*16+h+u)*window+j+d];
                a[u]=fmaf(p,lo,a[u]);
                c[u]=fmaf(p,hi,c[u]);
            }
        }
    }
#pragma unroll
    for(int u=0;u<Heads;u++) {
        auto dst=partial+((r*16+h+u)*slices+blockIdx.x)*256;
        dst[t*2]=a[u];
        dst[t*2+1]=c[u];
    }
}
__global__ void finish_attention(KV cache,const B* qg,const float* partial,B* out) {
    int r=blockIdx.y,h=blockIdx.x,t=threadIdx.x;
    int count=(length(cache.step->pos+cache.offset+r+1)+63)/64;
    float v=0;
    for(int i=0;i<count;i++) v+=partial[((r*16+h)*slices+i)*256+t];
    __shared__ float tmp[256];
    float value=fwht<256>(roundb(v),tmp)*sign256(t)/16;
    out[(r*16+h)*256+t]=b(value*sigmoid(f(qg[r*8192+h*512+256+t])));
}
inline void attention(Math& op,const Layer& l,KV cache,const B* x,B* y,int m,int max_pos,bool bf_index,bool seed_only=false) {
    Mark mark(op.scratch);
    auto s=op.s;
    auto qg=op.proj(x,l.get("attn_qg"),m);
    auto k=op.proj(x,l.get("attn_k"),m);
    auto v=op.proj(x,l.get("attn_v"),m);
    auto q=op.scratch.take<B>(m*4096);
    kv_append<<<dim3(20,m),256,0,s>>>(cache,qg,k,v,l.get("attn_q_norm").data,l.get("attn_k_norm").data,q);
    auto qk=op.proj(x,l.get("qsa_qk"),m);
    auto query=op.scratch.take<float>(m*512);
    index_rows<<<dim3(5,m),128,0,s>>>(cache,qk,l.get("qsa_q_norm").data,l.get("qsa_k_norm").data,query,bf_index);
    preserve_tail<<<8,128,0,s>>>(cache,qk,m);
    if(seed_only) return;
    // Append once, then reuse the same scratch for each group of queries.
    // Offsets affect causal bounds only. Page IDs remain absolute.
    int tile=std::min(128,m);
    auto scores=op.scratch.take<float>(tile*(max_pos/4));
    auto ids=op.scratch.take<int>(tile*window);
    auto logits=op.scratch.take<float>(tile*16*window);
    auto partial=op.scratch.take<float>(tile*16*slices*256);
    auto result=op.scratch.take<B>(m*4096);
    for(int base=0;base<m;base+=tile) {
        cache.offset=base;
        int rows=std::min(tile,m-base);
        int end=max_pos-(m-base-rows);
        int stride=end/4,bound=std::min(end,window);
        if(stride>512) {
            int blocks=(stride+127)/128;
            auto in=query+base*512;
            if(rows<8) index_scores<1><<<dim3(blocks,rows),128,0,s>>>(cache,in,scores,stride,rows);
            else index_scores<8><<<dim3(blocks,(rows+7)/8),128,0,s>>>(cache,in,scores,stride,rows);
        }
        select_blocks<<<rows,256,0,s>>>(cache,scores,stride,ids);
        attention_scores<8><<<dim3((bound+7)/8,rows,2),256,0,s>>>(cache,ids,q+base*4096,logits);
        softmax<<<rows*16,256,0,s>>>(cache,logits);
        if(rows<4) attend_values<4><<<dim3((bound+63)/64,rows,4),128,0,s>>>(cache,ids,logits,partial);
        else attend_values<8><<<dim3((bound+63)/64,rows,2),128,0,s>>>(cache,ids,logits,partial);
        finish_attention<<<dim3(16,rows),256,0,s>>>(cache,qg+base*8192,partial,result+base*4096);
    }
    op.linear(result,l.get("attn_output"),y,m);
}
}
