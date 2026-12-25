// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "attention.hpp"
#include "moe.hpp"
#include "draft_head.hpp"

namespace direct {
constexpr int vocab_size=248320;
static_assert(vocab_address(32)==vocab_size/2+32);
struct Candidate {float value;int id;};
constexpr int vocab_groups=(vocab_size+255)/256;
static_assert(vocab_size%512==0);
constexpr int shard_groups=vocab_groups/2;

__device__ inline Candidate best_in_block(Candidate c) {
    float peak=reduce<true>(c.value);
    int id=-int(reduce<true>(peak==c.value?-float(c.id):-float(vocab_size)));
    return {peak,id};
}

// The two shards span contiguous ranges of full 256-token blocks. Preserve
// global IDs so ties always select the smallest token across both ranks.
__global__ void vocab_blocks(const B* logits,Candidate* blocks,int first,bool striped=false) {
    int i=blockIdx.x*256+threadIdx.x;
    int row=blockIdx.y*gridDim.x;
    Candidate best=best_in_block({f(logits[row*256+i]),striped?vocab_address(first+i):first+i});
    if(!threadIdx.x) blocks[row+blockIdx.x]=best;
}
template<int Groups>
__global__ void top_token(const Candidate* blocks,const Candidate* peer,
                          Candidate* winner,int* output) {
    int row=blockIdx.x,t=threadIdx.x;
    Candidate best={-INFINITY,vocab_size};
    if(!t && peer) best=peer[row];
    for(int i=t;i<Groups;i+=256) {
        auto v=blocks[row*Groups+i];
        if(v.value>best.value || (v.value==best.value && v.id<best.id)) best=v;
    }
    best=best_in_block(best);
    if(!t) {
        if(winner) winner[row]=best;
        else output[row]=isfinite(best.value)?best.id:-1;
    }
}

// One wave tests 32 upper bounds at once and evaluates only the live
// bits in increasing token order. Exact scores are rounded before the
// max, just as if materialized into the BF16 logits matrix.
__global__ void refine_blocks(const B* x,Matrix w,const float* threshold,const B* upper,
                              Candidate* winners,int first,bool striped=false) {
    int lane=threadIdx.x%32,row=blockIdx.y;
    int base=blockIdx.x*256+(threadIdx.x&~31);
    unsigned mask=unsigned(__ballot(f(upper[row*w.n+base+lane])>=threshold[row]));
    int token=striped?vocab_address(first+base):first+base;
    Candidate best={-INFINITY,token};
    while(mask) {
        int j=base+__ffs(mask)-1;
        float value=roundb(dot(x+row*2048,w.data+j*2048,2048));
        if(!lane && value>best.value) best={value,token+(j-base)};
        mask&=mask-1;
    }
    best=best_in_block(best);
    if(!threadIdx.x) winners[row*gridDim.x+blockIdx.x]=best;
}

inline void screen_blocks(hipStream_t s,ExactScreen& index,const B* x,Matrix w,B* logits,
                          Candidate* blocks,int rows,int first,bool striped=false) {
    require(w.n%256==0,"screen reduction requires complete token blocks");
    index.bounds(s,x,w,logits,rows);
    refine_blocks<<<dim3(w.n/256,rows),256,0,s>>>(x,w,index.threshold,logits,blocks,first,striped);
    check(hipGetLastError());
}

// Each rank reduces its own vocabulary. Transfer a single (score, ID)
// pair per row, including every position of a verification block.
inline void vocabulary(Peer& peer,Math& op,const B* x,Matrix lm,int* next,int m,ExactScreen* screen) {
    auto& worker=*peer.worker;
    size_t bytes=m*2048*sizeof(B), reply=m*sizeof(Candidate);
    require(((m>=1 && m<=4) || ((m==6 || m==8) && peer.wide && !lm.packed)) && lm.n==vocab_size/2 && bytes<=peer.capacity &&
            reply*(shard_groups+1)<=peer.capacity,"invalid TP2 vocabulary packet");
    auto logits=op.scratch.take<B>(m*lm.n);
    auto blocks=op.scratch.take<Candidate>(m*shard_groups);
    auto remote=op.scratch.take<Candidate>(m);
    auto run=[&](hipStream_t stream,Matrix w,const B* a,B* y,ExactScreen* index) {
        if(index) return index->project(stream,a,w,y,m);
        int grid=w.n/8;
        if(w.packed) {linear_i8(stream,a,w,y,m);return;}
        if(m==1) gemv<<<grid,256,0,stream>>>(a,w,y);
        if(m==2) verify_mv<2><<<grid,256,0,stream>>>(a,w,y);
        if(m==3) verify_mv<3><<<grid,256,0,stream>>>(a,w,y);
        if(m==4) verify_mv<4><<<grid,256,0,stream>>>(a,w,y);
        if(m==6) verify_mv<6><<<grid,256,0,stream>>>(a,w,y);
        if(m==8) verify_mv<8><<<grid,256,0,stream>>>(a,w,y);
        check(hipGetLastError());
    };
    // The fused refinement still reads x when writing partial winners.
    // Keep those blocks out of the packet until the final top_token.
    bool fused=screen && screen->fused;
    auto packet=static_cast<Candidate*>(worker.packet.ptr);
    auto winner=packet+shard_groups*m;
    peer.issue(op.s,{x,winner,remote,bytes,reply},[&](hipStream_t s) {
        Mark reset(worker.staging);
        auto local=fused?worker.staging.take<Candidate>(shard_groups*m):packet;
        auto input=static_cast<B*>(worker.packet.ptr);
        if(fused) screen_blocks(s,*worker.screen,input,worker.lm,worker.output,local,m,lm.n,peer.striped);
        else {
            run(s,worker.lm,input,worker.output,screen?worker.screen.get():nullptr);
            vocab_blocks<<<dim3(shard_groups,m),256,0,s>>>(worker.output,local,lm.n,peer.striped);
        }
        top_token<shard_groups><<<m,256,0,s>>>(local,nullptr,winner,nullptr);
        check(hipGetLastError());
    });
    if(fused) screen_blocks(op.s,*screen,x,lm,logits,blocks,m,0,peer.striped);
    else {
        run(op.s,lm,x,logits,screen);
        vocab_blocks<<<dim3(shard_groups,m),256,0,op.s>>>(logits,blocks,0,peer.striped);
    }
    peer.join(op.s);
    top_token<shard_groups><<<m,256,0,op.s>>>(blocks,remote,nullptr,next);
}
inline void sample_rows(Math& op,const Layer& head,Matrix lm,const B* h,int* next,int m,Peer* peer,
                        ExactScreen* screen=nullptr,const ProposalHead* proposal=nullptr) {
    // Project all eight positions in a single traversal of each BF16
    // vocabulary shard. The W8A8 workspace still holds four rows.
    if(m>4 && !((m==6 || m==8) && op.wide && !lm.packed)) {
        sample_rows(op,head,lm,h,next,4,peer,screen);
        sample_rows(op,head,lm,h+4*8192,next+4,m-4,peer,screen);
        return;
    }
    Mark mark(op.scratch);
    auto x=op.scratch.take<B>(m*2048);
    hc(op,head,"output_",h,x,nullptr,m);
    if(peer && !proposal) return vocabulary(*peer,op,x,lm,next,m,screen);
    B* logits;
    if(proposal) logits=proposal->project(op,x,m);
    else if(screen) {
        logits=op.scratch.take<B>(m*lm.n);
        if(screen->fused) screen->bounds(op.s,x,lm,logits,m);
        else screen->project(op.s,x,lm,logits,m);
    } else logits=op.proj(x,lm,m);
    auto blocks=op.scratch.take<Candidate>(vocab_groups*m);
    if(screen && screen->fused && !proposal) {
        refine_blocks<<<dim3(vocab_groups,m),256,0,op.s>>>(x,lm,screen->threshold,logits,blocks,0);
    } else vocab_blocks<<<dim3(vocab_groups,m),256,0,op.s>>>(logits,blocks,0);
    top_token<vocab_groups><<<m,256,0,op.s>>>(blocks,nullptr,nullptr,next);
}
__global__ void draft_position(Step* dst,const Step* source,int delta) {
    *dst={source->slot,source->pos+delta};
}
template<int Width>
__global__ void draft_norm(const B* src,const int* ids,const B* weight,B* result) {
    int row=blockIdx.x;
    src+=(ids?ids[row]:row)*Width;
    float sum=0;
    for(int i=threadIdx.x;i<Width;i+=256) {
        float a=f(src[i]);
        sum+=a*a;
    }
    float inv=rsqrtf(reduce(sum)/Width+1.e-6f);
    for(int i=threadIdx.x;i<Width;i+=256)
        result[row*Width+i]=b(f(src[i])*inv*(1+f(weight[i])));
}
__global__ void add_embedding(const B* hidden,const B* features,B* h) {
    int i=blockIdx.x*256+threadIdx.x;
    h[i]=b(f(hidden[i])+f(features[i/8192*2048+i%2048]));
}
template<int N,int K,bool Gate>
__global__ void draft_mv(const B* x,const B* bank,const int* ids,B* out) {
    int r=blockIdx.y,j=blockIdx.x*8+threadIdx.x/32;
    float result=dot(x+(Gate?r/8:r)*K,bank+(ids[r]*N+j)*K,K);
    if(threadIdx.x%32==0) out[r*N+j]=b(result);
}
inline void draft_moe(Math& op,const Layer& l,const B* x,float* out,int m) {
    Mark reset(op.scratch);
    auto& buf=op.scratch;
    int rows=8*m;
    auto logits=op.proj(x,l.get("ffn_gate_inp"),m);
    auto ids=buf.take<int>(rows);
    auto gates=buf.take<float>(rows);
    auto gu=buf.take<B>(rows*1024);
    auto hidden=buf.take<B>(rows*512);
    auto result=buf.take<B>(rows*2048);
    auto s=op.s;
    route<<<m,256,0,s>>>(logits,ids,gates);
    draft_mv<1024,2048,true><<<dim3(128,rows),256,0,s>>>(x,l.draft_gu,ids,gu);
    gated<<<dim3(2,rows),256,0,s>>>(gu,hidden,nullptr,0);
    draft_mv<2048,512,false><<<dim3(256,rows),256,0,s>>>(hidden,l.draft_down,ids,result);
    auto pair=op.proj(x,l.get("ffn_gate_up_shexp"),m);
    gated<<<dim3(2,m),256,0,s>>>(pair,hidden,nullptr,0);
    auto shared=op.proj(hidden,l.get("ffn_down_shexp"),m);
    auto gate=op.proj(x,l.get("ffn_gate_shexp"),m);
    combine_experts<<<m*8,256,0,s>>>(result,nullptr,gates,shared,gate,out);
}

// Layer 40 consumes (trunk hidden[t], token[t+1]) at position t. The draft
// has its own KV pages but shares the physical-to-logical page assignment.
// Trunk recurrent versions are selected only after greedy verification.
struct Predictor {
    const Model& model;
    const Step* current;
    int depth,context;
    bool bf_index;
    bool replay=enabled("RCPTC_GDN_REPLAY");
    bool compact=replay && enabled("RCPTC_COMMIT_FUSE");
    int heads;
    Arena memory;
    Trial versions;
    KV kv;
    Step* position;
    B *carry,*verified,*work;
    int* drafts;
    Predictor(const Model& model_,const Step* step,int* table,int pages,int cap,int count,bool bf,bool split):
        model(model_),current(step),depth(count),context(cap),bf_index(bf),heads(split?16:32),
        // DFlash2 uses a private rolling cache, never the MTP attention layer.
        memory((count==7?0:size_t(pages)*sizeof(KVPage))+size_t(count+1)*((compact?2:replay?5:65)<<20)+(4<<20)) {
        position=memory.take<Step>(1);
        kv={count==7?nullptr:memory.take<KVPage>(pages),table,position,memory.take<B>(8*128),pages};
        carry=memory.take<B>(8192);
        work=memory.take<B>(8192);
        verified=memory.take<B>((depth+1)*8192);
        // Optional DFlash confidence follows the IDs in the same D2H transfer.
        drafts=memory.take<int>(depth==7?2*depth:depth);
        versions={memory.take<float>((depth+1)*30*(replay?update_size:scan_size)),
                  compact?nullptr:memory.take<float>((depth+1)*30*conv_size),
                  memory.take<float>((depth+1)*(compact?8192:ple_size)),replay,
                  compact?memory.take<B>((depth+1)*30*8192):nullptr};
    }

    // Only the normalized input projections and QSA are needed to seed
    // private history. MLP and vocabulary output are needed for proposals.
    void layer(Math& op,const B* hidden,const int* ids,int m,int delta,bool generate) {
        Mark mark(op.scratch);
        auto s=op.s;
        auto& l=model.draft;
        auto a=op.scratch.take<B>(m*8192);
        auto e=op.scratch.take<B>(m*2048);
        draft_position<<<1,1,0,s>>>(position,current,delta);
        draft_norm<8192><<<m,256,0,s>>>(hidden,nullptr,l.get("pre_fc_norm_hidden").data,a);
        draft_norm<2048><<<m,256,0,s>>>(model.embed.data,ids,l.get("pre_fc_norm_embedding").data,e);
        auto z=op.proj(a,l.get("fc_hidden"),m*4);
        auto features=op.proj(e,l.get("fc_embedding"),m);
        auto h=generate?work:op.scratch.take<B>(m*8192);
        add_embedding<<<m*32,256,0,s>>>(z,features,h);
        auto x=op.scratch.take<B>(m*2048);
        auto g=op.scratch.take<B>(m*4);
        auto y=op.scratch.take<B>(m*2048);
        hc(op,l,"attn_",h,x,g,m);
        attention(op,l,kv,x,y,m,context,bf_index,!generate);
        if(!generate) return;
        inject<<<m*32,256,0,s>>>(h,g,y);
        hc(op,l,"ffn_",h,x,g,m);
        auto out=op.scratch.take<float>(m*2048);
        draft_moe(op,l,x,out,m);
        inject<<<m*32,256,0,s>>>(h,g,out);
    }
    void seed(Math& op,const B* h,const int* ids,int m,bool first) {
        Mark reset(op.scratch);
        if(first) {
            if(m>1) layer(op,h,ids+1,m-1,0,false);
        } else {
            auto shifted=op.scratch.take<B>(m*8192);
            copy(op,shifted,carry,8192);
            if(m>1) copy(op,shifted+8192,h,(m-1)*8192);
            layer(op,shifted,ids,m,-1,false);
        }
        copy(op,carry,h+(m-1)*8192,8192);
    }
    void propose(Math& op,const int* input,Peer* peer,const ProposalHead* head,int count) {
        op.strict=true;
        for(int i=0;i<count;i++) {
            layer(op,i?work:carry,i?drafts+i-1:input,1,i-1,true);
            sample_rows(op,model.draft,model.lm,work,drafts+i,1,peer,nullptr,head);
        }
        op.strict=false;
        check(hipGetLastError());
    }
    void commit(Math& op,const int* input,int keep,float* gdn,float* conv,float* ple) {
        int last=keep-1;
        if(compact) commit_prefix(op.s,gdn,conv,ple,versions,keep,heads);
        else {
            if(replay) commit_updates(op.s,gdn,versions,keep,heads);
            else copy(op,gdn,versions.gdn+last*30*scan_size,30*scan_size);
            copy(op,conv,versions.conv+last*30*conv_size,30*conv_size);
            copy(op,ple,versions.ple+last*ple_size,ple_size);
        }
        if(depth==7) return; // DFlash2 seeds its private cache from committed taps.
        // Replace draft-derived KV with teacher-forced KV up to keep-1.
        // Later positions are unreachable and will be overwritten.
        if(last) layer(op,verified,input+1,last,0,false);
        copy(op,carry,verified+last*8192,8192);
    }
    template<class T> static void copy(Math& op,T* dst,const T* src,size_t count) {
        check(hipMemcpyAsync(dst,src,count*sizeof(T),hipMemcpyDeviceToDevice,op.s));
    }
};
}
