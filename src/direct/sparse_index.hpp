// SPDX-License-Identifier: Apache-2.0
#pragma once
// Included inside namespace direct. Every group is scored with 128
// ordered FP32 FMAs per head, including on a partial final page.
__global__ void paged_scores(KV cache,const float* __restrict__ query,float* scores,
                             int stride,int rows) {
    int first=blockIdx.x*64,base=blockIdx.y*16,t=threadIdx.x;
    int pos=cache.step->pos+cache.offset;
    int groups=(pos+min(base+16,rows))/4;
    if(groups<=512 || first>=groups) return;
    const auto& page=cache.page(first*4);
    // Transpose one slice of 64 keys and 16 queries x four heads.
    // Each lane accumulates four keys by four heads of one query.
    __shared__ float keys[32][65],queries[32][65];
    float accum[4][4]{};
    int col=(t%16)*4,row=t/16;
#pragma unroll 1
    for(int offset=0;offset<128;offset+=32) {
        int g=t/4,part=t%4*8+offset;
        Vec k{};
        if(first+g<groups) k=*reinterpret_cast<const Vec*>(page.index[g]+part);
        auto q=query+(min(base+g/4,rows-1)*4+g%4)*128+part;
        using Four=float __attribute__((ext_vector_type(4)));
        auto lo=*reinterpret_cast<const Four*>(q);
        auto hi=*reinterpret_cast<const Four*>(q+4);
        __syncthreads();
#pragma unroll
        for(int i=0;i<8;i++) {
            keys[(t%4)*8+i][g]=f(k[i]);
            queries[(t%4)*8+i][g]=i<4?lo[i%4]:hi[i%4];
        }
        __syncthreads();
#pragma unroll 8
        for(int i=0;i<32;i++) {
#pragma unroll
            for(int a=0;a<4;a++)
#pragma unroll
                for(int h=0;h<4;h++)
                    accum[a][h]=fmaf(queries[i][row*4+h],keys[i][col+a],accum[a][h]);
        }
    }
    int r=base+row,n=(pos+r+1)/4;
    if(r>=rows || n<=512) return;
#pragma unroll
    for(int a=0;a<4;a++) if(first+col+a<n) {
        auto p=accum[a];
        scores[r*stride+first+col+a]=(fmaxf(p[0],0.f)+fmaxf(p[1],0.f))+
                                      (fmaxf(p[2],0.f)+fmaxf(p[3],0.f));
    }
}

// Replicate hot exponent bins. Ownership of each consecutive range is
// fixed by wave, so equal scores retain their original time order.
__global__ void select_waves(KV cache,const float* scores,int stride,int* ids) {
    int r=blockIdx.x,t=threadIdx.x,visible=cache.step->pos+cache.offset+r+1,n=visible/4;
    if(n<=512) {
        for(int i=t;i<visible;i+=1024) ids[r*window+i]=i;
        return;
    }
    __shared__ int hist[256][8],counts[256],keep[512],rank;
    __shared__ float value[512];
    __shared__ unsigned pivot;
    scores+=r*stride;
    if(!t) {rank=512;pivot=0;}
    __syncthreads();
    unsigned mask=0;
    for(int shift=24;shift>=0;shift-=8) {
        hist[t/8][t%8]=0;
        hist[t/8+128][t%8]=0;
        __syncthreads();
        for(int i=t;i<n;i+=1024) {
            unsigned x=__float_as_uint(scores[i]);
            if((x&mask)==pivot) atomicAdd(&hist[(x>>shift)&255][t%8],1);
        }
        __syncthreads();
        if(t<256) {
            int count=0;
            for(int j=0;j<8;j++) count+=hist[t][j];
            counts[t]=count;
        }
        __syncthreads();
        if(!t) {
            int bin=255;
            while(bin>0 && rank>counts[bin]) rank-=counts[bin--];
            pivot|=unsigned(bin)<<shift;
        }
        mask|=255u<<shift;
        __syncthreads();
    }
    int wave=t/32,lane=t%32;
    int lo=n*wave/32,hi=n*(wave+1)/32;
    constexpr int pack=1<<19;
    int count=0;
    for(int i=lo+lane;i<hi;i+=32) {
        auto x=__float_as_uint(scores[i]);
        count+=int(x>pivot)*pack+int(x==pivot);
    }
    for(int d=16;d;d/=2) count+=__shfl_xor(count,d,32);
    if(!lane) counts[wave]=count;
    __syncthreads();
    int prefix=0;
    for(int j=0;j<wave;j++) prefix+=counts[j];
    int greater=prefix/pack,equal=prefix%pack;
    for(int start=lo;start<hi;start+=32) {
        int i=start+lane;
        unsigned x=i<hi?__float_as_uint(scores[i]):0;
        unsigned gt=__ballot(i<hi && x>pivot),eq=__ballot(i<hi && x==pivot);
        unsigned before=(1u<<lane)-1;
        int at=equal+__popc(eq&before);
        if(gt&(1u<<lane)) keep[greater+__popc(gt&before)]=i;
        if((eq&(1u<<lane)) && at<rank) keep[512-rank+at]=i;
        greater+=__popc(gt);
        equal+=__popc(eq);
    }
    __syncthreads();
    if(t<512) value[t]=scores[keep[t]];
    __syncthreads();
    for(int size=2;size<=512;size*=2) for(int d=size/2;d;d/=2) {
        if(t<256) {
            int a=t/d*(2*d)+t%d,b=a+d;
            int x=keep[a],y=keep[b];
            float u=value[a],v=value[b];
            if((u<v || (u==v && x>y)) != bool(a&size)) {
                keep[a]=y;keep[b]=x;
                value[a]=v;value[b]=u;
            }
        }
        __syncthreads();
    }
    for(int i=t;i<2048;i+=1024) ids[r*window+i]=keep[i/4]*4+i%4;
    if(t<visible%4) ids[r*window+2048+t]=n*4+t;
}
