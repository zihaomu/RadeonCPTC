// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "predictor.hpp"
#include "draft_policy.hpp"
#include <cstdio>
#include <fstream>

namespace direct {
namespace df {
constexpr int block=8, ring=2048, pitch=ring+block, top=16;
__global__ void tap(const B* x,B* taps,int part) {
    int i=blockIdx.x*256+threadIdx.x;
    taps[(i/2048*5+part)*2048+i%2048]=x[i];
}
__global__ void embed(const int* ids,const B* table,B* x) {
    int i=blockIdx.x*256+threadIdx.x;
    x[i]=table[(i<2048?*ids:248077)*2048+i%2048];
}
__global__ void norm(const B* x,const B* w,B* y) {
    int base=blockIdx.x*2048;
    float sum=0;
    for(int i=threadIdx.x;i<2048;i+=256) {
        float a=f(x[base+i]);
        sum+=a*a;
    }
    float inv=rsqrtf(reduce(sum)/2048+1.e-6f);
    for(int i=threadIdx.x;i<2048;i+=256) y[base+i]=b(f(x[base+i])*inv*f(w[i]));
}
__global__ void conv(const B* x,const B* delta,const B* base,B* out,bool residual) {
    int i=blockIdx.x*256+threadIdx.x,j=i%2048;
    auto d=delta+i/2048*512+j/16;
    float a=(f(base[j])+f(d[0]))*f(x[i]);
    if(i>=2048) a+=(f(base[2048+j])+f(d[128]))*f(x[i-2048]);
    out[i]=b(residual?f(out[i])+roundb(a):a);
}
__global__ void gate(const B* a,B* up) {
    int i=blockIdx.x*256+threadIdx.x;
    up[i]=b(f(up[i])*silu(f(a[i])));
}
// Committed K/V occupy a ring. The 8 non-causal draft positions occupy
// independent slots so that a rejection cannot evict a committed key.
__global__ void rotary(const Step* step,B* cache,const B* k,const B* v,const B* kn,
                       B* q,const B* qn) {
    int h=blockIdx.x,t=threadIdx.x,r=blockIdx.y,pos=step->pos+r;
    auto row=cache+(q?ring+r:pos%ring)*512;
    bool query=h>=2;
    auto src=query?q+r*2048+(h-2)*128:k+r*256+h*128;
    auto dst=query?q+r*2048+(h-2)*128:row+h*128;
    auto w=query?qn:kn;
    float a=f(src[t]);
    __shared__ float tmp[128];
    tmp[t]=roundb(a*rsqrtf(reduce(a*a)/128+1.e-6f)*f(w[t]));
    __syncthreads();
    float angle=float(pos)*powf(1.e7f,-float(t%64)/64.f);
    dst[t]=b(tmp[t]*cosf(angle)+(t<64?-1.f:1.f)*tmp[t^64]*sinf(angle));
    if(!query) row[256+h*128+t]=v[r*256+h*128+t];
}
__host__ __device__ inline int start(int pos,int r) {return max(0,pos+r+1-ring);}
// The local DFlash2 checkpoint declares a causal 2048-token window.
// Masked rows can only see the anchor and the current or earlier masks.
__host__ __device__ inline int finish(int pos,int r,bool causal) {
    return pos+(causal?r+1:block);
}
__device__ inline int index(int pos,int p) {return p<pos?p%ring:ring+p-pos;}
__global__ void score(const Step* step,const B* cache,const B* q,float* weights,bool causal) {
    int pos=step->pos,h=blockIdx.y,r=blockIdx.z,lane=threadIdx.x%32;
    int col=blockIdx.x*8+threadIdx.x/32,p=start(pos,r)+col;
    if(p>=finish(pos,r,causal)) return;
    auto k=cache+index(pos,p)*512+(h/8)*128;
    float a=0;
    for(int i=lane;i<128;i+=32) a+=f(q[(r*16+h)*128+i])*f(k[i]);
    a=wave_sum(a);
    if(!lane) weights[(r*16+h)*pitch+col]=a*0.08838834765f;
}
__global__ void normalize(const Step* step,float* weights,bool causal) {
    int r=blockIdx.x/16,t=threadIdx.x;
    int n=finish(step->pos,r,causal)-start(step->pos,r);
    auto p=weights+blockIdx.x*pitch;
    float peak=-INFINITY;
    for(int j=t;j<n;j+=256) peak=fmaxf(peak,p[j]);
    peak=reduce<true>(peak);
    float sum=0;
    for(int j=t;j<n;j+=256) sum+=(p[j]=expf(p[j]-peak));
    sum=reduce(sum);
    for(int j=t;j<n;j+=256) p[j]/=sum;
}
__global__ void values(const Step* step,const B* cache,const float* weights,B* out,bool causal) {
    int h=blockIdx.x%16,r=blockIdx.x/16,t=threadIdx.x,pos=step->pos;
    int begin=start(pos,r);
    float sum=0;
    for(int p=begin+t/128;p<finish(pos,r,causal);p+=8)
        sum+=f(cache[index(pos,p)*512+256+(h/8)*128+t%128])*weights[blockIdx.x*pitch+p-begin];
    __shared__ float partial[1024];
    partial[t]=sum;
    __syncthreads();
    if(t<128) {
        for(int i=1;i<8;i++) sum+=partial[t+i*128];
        out[blockIdx.x*128+t]=b(sum);
    }
}

// Exact top 16 by reducing the sorted winners of 1024-logit partitions.
constexpr int groups=(vocab_size+1023)/1024;
__device__ inline bool better(Candidate a,Candidate b) {
    return a.value>b.value || (a.value==b.value && a.id<b.id);
}
template<bool Merge>
__global__ void shortlist(const B* logits,Candidate* parts,Candidate* winners) {
    int r=blockIdx.y;
    constexpr int count=Merge?(groups*top+255)/256:4;
    Candidate local[count];
    for(int j=0;j<count;j++) {
        int i=threadIdx.x+256*j+blockIdx.x*1024;
        local[j]={-INFINITY,vocab_size};
        if constexpr(Merge) {
            if(i<groups*top) local[j]=parts[r*groups*top+i];
        } else if(i<vocab_size) local[j]={f(logits[r*vocab_size+i]),i};
    }
    for(int k=0;k<top;k++) {
        int a=0;
        for(int j=1;j<count;j++) if(better(local[j],local[a])) a=j;
        Candidate best=best_in_block(local[a]);
        if(!threadIdx.x) {
            if constexpr(Merge) winners[r*top+k]=best;
            else parts[(r*groups+blockIdx.x)*top+k]=best;
        }
        if(local[a].id==best.id) local[a]={-INFINITY,vocab_size};
    }
}
// The low-bit head proposes the candidate set. Re-evaluate only those words using
// the frozen BF16 LM head and the draft hidden rows, before applying
// predecessor bias. No target state or unverified token is committed.
__global__ void rescore(const B* x,Matrix lm,const B* upper,Candidate* choices,bool striped=false) {
    int r=blockIdx.y,i=r*top+blockIdx.x*8+threadIdx.x/32;
    int id=choices[i].id;
    if(id<0 || id>=vocab_size) return;
    if(striped) id=vocab_address(id);
    const B* w=id<lm.n?lm.data+id*2048:upper+(id-lm.n)*2048;
    float value=roundb(dot(x+r*2048,w,2048));
    if(threadIdx.x%32==0) choices[i].value=value;
}
__global__ void walk(const int* anchor,const Candidate* choices,const B* projection,
                      const B* pred,const B* succ,int* drafts,int count=block-1,bool confidence=false,
                      const int* hints=nullptr,Policy policy={},Example* trace=nullptr) {
    int lane=threadIdx.x%32,j=threadIdx.x/32;
    __shared__ Candidate options[top];
    __shared__ int last;
    __shared__ bool following;
    if(!threadIdx.x) {
        last=*anchor;
        following=hints!=nullptr;
    }
    for(int r=0;r<count;r++) {
        __syncthreads();
        Candidate c=choices[r*top+j];
        float bias=0;
        if(last>=0 && last<vocab_size && c.id<vocab_size)
            for(int t=lane;t<256;t+=32)
                bias+=f(pred[last*256+t])*f(projection[r*256+t])*f(succ[c.id*256+t]);
        bias=wave_sum(bias);
        if(!lane) {
            float bonus=following && hints[r]==c.id?1.5f:0.f;
            if(trace) trace[r*top+j]={c.id,c.value,bias};
            float value=c.value+bias;
            if(policy.active) {
                auto w=policy.bands[r==0?0:r<3?1:2];
                value=c.value*w.lm+bias*w.transition+(j==0?w.first:j==1?w.second:0.f);
            }
            options[j]={value+bonus,c.id};
        }
        __syncthreads();
        if(!threadIdx.x) {
            auto best=options[0];
            for(int i=1;i<top;i++) if(better(options[i],best)) best=options[i];
            drafts[r]=last=isfinite(best.value)?best.id:-1;
            if(following && last!=hints[r]) following=false;
            if(confidence) {
                // The probability is conditional on the draft shortlist,
                // never a target acceptance decision. Copy it with the IDs.
                float mass=0;
                for(int i=0;i<top;i++) mass+=expf(options[i].value-best.value);
                if(policy.active && isfinite(mass) && mass>=1.f) {
                    auto w=policy.bands[r==0?0:r<3?1:2];
                    float odds=-logf(fmaxf(mass-1.f,1.e-6f));
                    mass=1.f+expf(-(w.offset+w.slope*odds));
                }
                drafts[count+r]=isfinite(mass) && mass>=1.f?int(65535.f/mass):0;
            }
        }
    }
}
// The selector conditions each proposal on the preceding word. Expand its
// shortlists once, without evaluating another transformer or target row.
__global__ void transitions(const int* anchor,const Candidate* choices,const B* projection,
                            const B* pred,const B* succ,float* scores) {
    int r=blockIdx.y,i=blockIdx.x,j=threadIdx.x/32,lane=threadIdx.x%32;
    if(!r && i) return;
    int last=r?choices[(r-1)*top+i].id:*anchor;
    Candidate c=choices[r*top+j];
    float bias=0;
    if(last>=0 && last<vocab_size && c.id>=0 && c.id<vocab_size)
        for(int t=lane;t<256;t+=32)
            bias+=f(pred[last*256+t])*f(projection[r*256+t])*f(succ[c.id*256+t]);
    bias=wave_sum(bias);
    if(!lane) scores[(r*top+i)*top+j]=c.value+bias;
}

// Maximize the expected length of the accepted prefix under the draft
// distribution. A miss makes all subsequent proposals worthless. For each
// predecessor i, V[r,i] = max_j P(j|i) * (1 + V[r+1,j]). The target still
// verifies a single path. Report the chosen conditional mass, not V.
__global__ void choose_path(const Candidate* choices,const float* scores,int* drafts,
                            int count,bool confidence) {
    static_assert(top==16);
    int i=threadIdx.x/top,j=threadIdx.x%top;
    __shared__ float suffix[2][top];
    __shared__ int take[block-1][top],quality[block-1][top];
    if(!j) suffix[count%2][i]=0;
    __syncthreads();
    for(int r=count-1;r>=0;r--) {
        float value=scores[(r*top+(r?i:0))*top+j];
        float peak=value;
        for(int d=top/2;d;d/=2) peak=fmaxf(peak,__shfl_xor(peak,d,top));
        float p=expf(value-peak),mass=p;
        for(int d=top/2;d;d/=2) mass+=__shfl_xor(mass,d,top);
        p/=mass;
        float expected=p*(1+suffix[(r+1)%2][j]);
        int id=choices[r*top+j].id,k=j;
        for(int d=top/2;d;d/=2) {
            float other=__shfl_xor(expected,d,top),q=__shfl_xor(p,d,top);
            int word=__shfl_xor(id,d,top),index=__shfl_xor(k,d,top);
            if(other>expected || (other==expected && word<id)) {
                expected=other;p=q;id=word;k=index;
            }
        }
        if(!j) {
            suffix[r%2][i]=expected;
            take[r][i]=isfinite(expected)?k:-1;
            if(confidence) quality[r][i]=isfinite(p)?int(65535.f*p):0;
        }
        __syncthreads();
    }
    if(!threadIdx.x) {
        int prev=0;
        for(int r=0;r<count;r++) {
            int k=take[r][prev];
            drafts[r]=k<0?-1:choices[r*top+k].id;
            if(confidence) drafts[count+r]=quality[r][prev];
            prev=k<0?0:k;
        }
    }
}
struct Block {
    Matrix an,fn,ac,ab,fc,fb,q,k,v,o,qn,kn,gate,up,down;
    B* cache;
};
struct Draft {
    static constexpr size_t bytes=790317568;
    Policy policy=Policy::load(option("RCPTC_DRAFT_POLICY"));
    std::unique_ptr<FILE,decltype(&std::fclose)> teacher{nullptr,&std::fclose};
    Example* examples=nullptr;
    int sequence=0;
    // Log only verified contexts. After a mismatch the subsequent draft
    // inputs no longer correspond to the teacher trajectory.
    void label(const int* target,int count,int round) {
        if(!round) ++sequence;
        Example host[(block-1)*top];
        check(hipMemcpy(host,examples,count*top*sizeof(Example),hipMemcpyDeviceToHost));
        for(int r=0;r<count;r++) {
            auto file=teacher.get();
            std::fprintf(file,"%d %d %d %d",sequence,round,r,target[r]);
            for(int j=0;j<top;j++) {
                auto a=host[r*top+j];
                std::fprintf(file," %d %.9g %.9g",a.id,double(a.lm),double(a.bias));
            }
            std::fputc('\n',file);
        }
        require(!std::ferror(teacher.get()) && !std::fflush(teacher.get()),"teacher trace write failed");
    }
    bool path_search=enabled("RCPTC_DRAFT_PATH");
    bool lookup=enabled("RCPTC_DRAFT_LOOKUP");
    bool causal=enabled("RCPTC_DRAFT_CAUSAL");
    bool rerank,striped;
    size_t extra_weights;
    Arena storage;
    B* upper=nullptr;
    B* taps;
    Matrix fc,hidden,norm_w,proj,pred,succ,lm;
    Block layers[5];
    Draft(const char* path,int chunk,const Model& model,Peer* peer,bool compressed_head):
        rerank(compressed_head && enabled("RCPTC_DRAFT_RERANK")),striped(peer && peer->striped),
        extra_weights(!peer?0:!compressed_head?size_t(vocab_size)*4096:rerank?size_t(vocab_size)*2048:0),
        storage(bytes+size_t(chunk)*20480+(16<<20)+extra_weights) {
        require(!path_search || !lookup,"draft path and lookup select different policies");
        auto trace=option("RCPTC_TEACHER_TRACE");
        require(!(path_search || lookup || rerank) || (!policy.active && trace.empty()),
                "distillation requires the unmodified selector");
        require(!policy.active || trace.empty(),"collect training traces with the base selector");
        std::ifstream stream(path,std::ios::binary|std::ios::ate);
        require(stream && stream.tellg()==std::streamoff(bytes+8),"wrong DFlash2 sidecar size");
        char magic[8];
        stream.seekg(0);
        stream.read(magic,8);
        require(!std::memcmp(magic,"RCDF2Q4\1",8),"wrong DFlash2 version");
        auto read=[&](int n,int k) {
            std::vector<B> buf(size_t(n)*k);
            require(bool(stream.read(reinterpret_cast<char*>(buf.data()),buf.size()*2)),"short DFlash2 read");
            return Matrix{storage.upload<B>(buf.data(),buf.size()),n,k};
        };
        fc=read(2048,10240);
        hidden=read(1,2048);
        for(auto& l:layers) {
            l.an=read(1,2048);l.fn=read(1,2048);
            l.ac=read(512,2048);l.ab=read(4,2048);
            l.fc=read(512,2048);l.fb=read(4,2048);
            l.q=read(2048,2048);l.k=read(256,2048);l.v=read(256,2048);l.o=read(2048,2048);
            l.qn=read(1,128);l.kn=read(1,128);
            l.gate=read(6144,2048);l.up=read(6144,2048);l.down=read(2048,6144);
            l.cache=storage.take<B>(pitch*512);
        }
        norm_w=read(1,2048);proj=read(256,2048);
        pred=read(vocab_size,256);succ=read(vocab_size,256);
        taps=storage.take<B>(chunk*10240);
        if(!trace.empty()) {
            examples=storage.take<Example>((block-1)*top);
            teacher.reset(std::fopen(trace.c_str(),"wx"));
            require(bool(teacher),"teacher trace must be a new writable file");
        }
        lm=model.lm;
        if(peer && rerank) {
            // Only the missing half is mirrored once. Do not issue a new
            // cross-device exchange on every draft position.
            upper=storage.take<B>(extra_weights/sizeof(B));
            check(hipMemcpyPeer(upper,0,peer->worker->lm.data,1,extra_weights));
        } else if(peer && !compressed_head) {
            // The selector needs a global top-16, not the two target argmaxes.
            size_t half=size_t(vocab_size/2)*2048;
            lm={storage.take<B>(half*2),vocab_size,2048};
            check(hipMemcpy(lm.data,model.lm.data,half*2,hipMemcpyDeviceToDevice));
            check(hipMemcpyPeer(lm.data+half,0,peer->worker->lm.data,1,half*2));
            if(striped) swap_strips(lm.data,vocab_size/2);
        }
    }
    void seed(Math& op,const Step* step,int rows,int offset=0) {
        Mark reset(op.scratch);
        auto c=op.proj(taps+offset*10240,fc,rows);
        norm<<<rows,256,0,op.s>>>(c,hidden.data,c);
        for(auto& l:layers) {
            Mark layer(op.scratch);
            auto k=op.proj(c,l.k,rows);
            auto v=op.proj(c,l.v,rows);
            rotary<<<dim3(2,rows),128,0,op.s>>>(step,l.cache,k,v,l.kn.data,nullptr,nullptr);
        }
    }
    void propose(Math& op,const Step* step,const int* input,const Model& model,int* drafts,const ProposalHead* head,int count,bool confidence=false) {
        Mark reset(op.scratch);
        auto s=op.s;
        // A causal checkpoint may skip unrequested masks. A bidirectional
        // block must keep all eight positions, including when verifying six.
        int width=causal && count==5?6:block;
        auto x=op.scratch.take<B>(width*2048);
        embed<<<width*8,256,0,s>>>(input,model.embed.data,x);
        for(auto& l:layers) {
            Mark layer(op.scratch);
            auto z=op.scratch.take<B>(width*2048);
            auto a=op.scratch.take<B>(width*2048);
            norm<<<width,256,0,s>>>(x,l.an.data,z);
            auto delta=op.proj(z,l.ac,width);
            conv<<<width*8,256,0,s>>>(z,delta,l.ab.data,a,false);
            auto q=op.proj(a,l.q,width);
            auto k=op.proj(a,l.k,width);
            auto v=op.proj(a,l.v,width);
            rotary<<<dim3(18,width),128,0,s>>>(step,l.cache,k,v,l.kn.data,q,l.qn.data);
            auto p=op.scratch.take<float>(width*16*pitch);
            score<<<dim3(pitch/8,16,width),256,0,s>>>(step,l.cache,q,p,causal);
            normalize<<<width*16,256,0,s>>>(step,p,causal);
            values<<<width*16,1024,0,s>>>(step,l.cache,p,a,causal);
            op.linear(a,l.o,z,width);
            conv<<<width*8,256,0,s>>>(z,delta+256,l.ab.data+4096,x,true);
            norm<<<width,256,0,s>>>(x,l.fn.data,z);
            delta=op.proj(z,l.fc,width);
            conv<<<width*8,256,0,s>>>(z,delta,l.fb.data,a,false);
            auto g=op.proj(a,l.gate,width);
            auto up=op.proj(a,l.up,width);
            gate<<<width*24,256,0,s>>>(g,up);
            op.linear(up,l.down,z,width);
            conv<<<width*8,256,0,s>>>(z,delta+256,l.fb.data+4096,x,true);
        }
        norm<<<width,256,0,s>>>(x,norm_w.data,x);
        auto logits=head?head->project(op,x+2048,count):op.proj(x,lm,width)+vocab_size;
        auto hp=op.proj(x,proj,width);
        auto parts=op.scratch.take<Candidate>((block-1)*groups*top);
        auto best=op.scratch.take<Candidate>((block-1)*top);
        shortlist<false><<<dim3(groups,count),256,0,s>>>(logits,parts,best);
        shortlist<true><<<dim3(1,count),256,0,s>>>(nullptr,parts,best);
        if(rerank) rescore<<<dim3(top/8,count),256,0,s>>>(x+2048,lm,upper,best,striped);
        if(path_search) {
            auto scores=op.scratch.take<float>(count*top*top);
            transitions<<<dim3(top,count),512,0,s>>>(input,best,hp+256,pred.data,succ.data,scores);
            choose_path<<<1,256,0,s>>>(best,scores,drafts,count,confidence);
        } else {
            walk<<<1,512,0,s>>>(input,best,hp+256,pred.data,succ.data,drafts,count,confidence,
                                lookup?input+1:nullptr,policy,examples);
        }
        check(hipGetLastError());
    }
};
}
}
