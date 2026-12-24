// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "attention.hpp"
#include "moe.hpp"
#include "weights.hpp"

namespace direct {
constexpr int vocab_size=248320;
constexpr int scan_size=32*128*128;
struct Candidate {float value;int id;};
__global__ void argmax(const B* logits,Candidate* blocks,int* output) {
    int i=blockIdx.x*256+threadIdx.x;
    float v=-INFINITY;
    int id=vocab_size;
    if(logits) {
        if(i<vocab_size) {v=f(logits[i]);id=i;}
    } else {
        for(;i<(vocab_size+255)/256;i+=256) {
            Candidate next=blocks[i];
            if(next.value>v || (next.value==v && next.id<id)) {v=next.value;id=next.id;}
        }
    }
    float peak=reduce<true>(v);
    int result=-int(reduce<true>(peak==v?-float(id):-float(vocab_size)));
    if(!threadIdx.x) {
        if(output) *output=isfinite(peak)?result:-1;
        else blocks[blockIdx.x]={peak,result};
    }
}
struct Graph {
    hipGraphExec_t exec=nullptr;
    Graph()=default;
    Graph(const Graph&)=delete;
    ~Graph() {if(exec) (void)hipGraphExecDestroy(exec);}
    template<class F> void capture(hipStream_t s,F body) {
        hipGraph_t graph=nullptr;
        check(hipStreamBeginCapture(s,hipStreamCaptureModeThreadLocal));
        try { body(); }
        catch(...) {
            (void)hipStreamEndCapture(s,&graph);
            if(graph) (void)hipGraphDestroy(graph);
            throw;
        }
        check(hipStreamEndCapture(s,&graph));
        auto status=hipGraphInstantiate(&exec,graph,nullptr,nullptr,0);
        (void)hipGraphDestroy(graph);
        check(status);
    }
};
struct Prompt {
    int id;
    std::vector<int> tokens;
    int pos=0,input=0;
    bool done=false;
    Clock::time_point begin,first,last;
    int64_t capture_us=0,replays=0;
    bool eos() const {return tokens.back()==248044 || tokens.back()==248046;}
};
struct Staging {
    void* host=nullptr;
    explicit Staging(size_t bytes) {check(hipHostMalloc(&host,bytes));}
    ~Staging() {(void)hipHostFree(host);}
    Staging(const Staging&)=delete;
};
inline int64_t elapsed(Clock::time_point x,Clock::time_point y) {
    return std::chrono::duration_cast<std::chrono::microseconds>(y-x).count();
}
struct Runner {
    const Model& model;
    Peer* peer;
    int context,chunk,page_count;
    bool graph,bf_index;
    Stream queue;
    Arena scratch,cache;
    Math op;
    Pool slots;
    Step* step;
    int *table,*input,*next;
    B* features;
    float *gdn,*conv,*ple_history;
    KV kv[10];
    Staging pinned;
    std::vector<Graph> graphs;

    Runner(const Model& m,int cap,int block,int requests,bool replay,bool bf16,Peer* other=nullptr):
        model(m),peer(other),context(cap),chunk(block),page_count((cap+page_size-1)/page_size),
        graph(replay),bf_index(bf16),
        scratch(size_t(block)*((1<<20)+cap)+(4<<20)),
        cache(10*size_t(page_count)*sizeof(KVPage)+size_t(requests)*(68<<20)+(8<<20)),
        op(queue.s,scratch),slots(requests,cap),pinned(size_t(block)*4100+sizeof(Step)),graphs(requests) {
        step=cache.take<Step>(1);
        table=cache.take<int>(page_count*requests);
        input=cache.take<int>(block);
        next=cache.take<int>(1);
        features=cache.take<B>(block*2048);
        gdn=cache.take<float>(requests*30*scan_size);
        conv=cache.take<float>(requests*30*3*8192);
        ple_history=cache.take<float>(requests*9*8192);
        for(auto& group:kv)
            group={cache.take<KVPage>(page_count),table,step,cache.take<B>(requests*3*128),page_count};
    }
    ~Runner() {(void)hipStreamSynchronize(queue.s);}

    // The large PLE n-gram table stays in the checkpoint mapping. Prepare only
    // the 16 selected records per token, before submitting the GPU work.
    void stage(const Prompt& req,int rows) {
        auto meta=static_cast<Step*>(pinned.host);
        auto tokens=reinterpret_cast<int*>(meta+1);
        auto z=reinterpret_cast<B*>(tokens+chunk);
        *meta={req.id,req.pos};
        for(int r=0;r<rows;r++) {
            int pos=req.pos+r;
            tokens[r]=req.tokens[pos];
            uint64_t mixed=0;
            bool mask=false;
            for(int j=0;j<3;j++) {
                int v=pos<j || mask?248044:req.tokens[pos-j];
                mask|=v==248044;
                mixed^=uint64_t(v)*uint64_t(model.mult[j]);
                if(!j) continue;
                int64_t value;
                std::memcpy(&value,&mixed,sizeof(value));
                for(int h=(j-1)*8;h<j*8;h++) {
                    int64_t mod=model.vocab[h];
                    size_t addr=model.offset[h]+(value%mod+mod)%mod;
                    const U* row=model.table+128*addr;
                    for(int i=0;i<128;i++) z[r*2048+h*128+i]=model.decode[row[i]];
                }
            }
        }
        auto send=[&](void* dst,const void* src,size_t bytes) {
            check(hipMemcpyAsync(dst,src,bytes,hipMemcpyHostToDevice,queue.s));
        };
        send(step,meta,sizeof(Step));
        send(input,tokens,rows*sizeof(int));
        send(features,z,rows*2048*sizeof(B));
    }
    void forward(int id,int rows,int bound,bool sample) {
        Mark reset(scratch);
        auto s=queue.s;
        auto h=scratch.take<B>(rows*8192);
        auto x=scratch.take<B>(rows*2048);
        auto g=scratch.take<B>(rows*4);
        auto y=scratch.take<B>(rows*2048);
        auto out=scratch.take<float>(rows*2048);
        embed_rows<<<rows*32,256,0,s>>>(input,model.embed.data,h);
        int scan=0;
        for(int i=0;i<40;i++) {
            const auto& l=model.layers[i];
            if(i==1) ple(op,l,step,ple_history,features,h,rows);
            hc(op,l,"attn_",h,x,g,rows);
            if(i%4==3) attention(op,l,kv[i/4],x,y,rows,bound,bf_index);
            else {
                recurrent(op,l,step,conv+scan*graphs.size()*3*8192,
                          gdn+(id*30+scan)*scan_size,x,y,rows);
                ++scan;
            }
            inject<<<rows*32,256,0,s>>>(h,g,y);
            hc(op,l,"ffn_",h,x,g,rows);
            moe(op,l,x,out,rows,peer);
            inject<<<rows*32,256,0,s>>>(h,g,out);
        }
        if(sample) {
            hc(op,model.final,"output_",h+(rows-1)*8192,x,nullptr,1);
            auto logits=op.proj(x,model.lm,1);
            constexpr int groups=(vocab_size+255)/256;
            auto blocks=scratch.take<Candidate>(groups);
            argmax<<<groups,256,0,s>>>(logits,blocks,nullptr);
            argmax<<<1,256,0,s>>>(nullptr,blocks,next);
        }
        check(hipGetLastError());
    }
    Prompt admit(std::vector<int> ids,int limit) {
        require(!ids.empty() && limit>0 && ids.size()<=size_t(context) &&
                ids.size()+limit-1<=size_t(context),"request exceeds context");
        for(int id:ids) require(id>=0 && id<vocab_size,"invalid token ID");
        int slot=slots.acquire();
        Prompt req{};
        req.id=slot;
        req.input=int(ids.size());
        req.tokens=std::move(ids);
        req.begin=Clock::now();
        const auto& pages=slots.extend(slot,req.input+limit-1);
        check(hipMemcpyAsync(table+slot*page_count,pages.data(),pages.size()*sizeof(int),
                             hipMemcpyHostToDevice,queue.s));
        // Stale KV is unreachable through the current position and tail count.
        // Recurrent state, unlike paged KV, must be explicitly cleared.
        check(hipMemsetAsync(gdn+slot*30*scan_size,0,30*scan_size*sizeof(float),queue.s));
        for(int i=0;i<30;i++) check(hipMemsetAsync(conv+(i*graphs.size()+slot)*3*8192,0,
            3*8192*sizeof(float),queue.s));
        check(hipMemsetAsync(ple_history+slot*9*8192,0,9*8192*sizeof(float),queue.s));
        return req;
    }
    void advance(Prompt& req,int limit) {
        bool decode=req.pos>=req.input;
        int rows=decode?1:std::min(chunk,req.input-req.pos);
        bool sample=req.pos+rows>=req.input;
        stage(req,rows);
        if(graph && decode) {
            auto& g=graphs.at(req.id);
            if(!g.exec) {
                queue.wait();
                auto start=Clock::now();
                g.capture(queue.s,[&]{forward(req.id,1,context,true);});
                req.capture_us=elapsed(start,Clock::now());
            }
            check(hipGraphLaunch(g.exec,queue.s));
            ++req.replays;
        } else forward(req.id,rows,req.pos+rows,sample);
        auto result=static_cast<int*>(pinned.host);
        if(sample) check(hipMemcpyAsync(result,next,sizeof(int),hipMemcpyDeviceToHost,queue.s));
        queue.wait();
        req.pos+=rows;
        if(!sample) return;
        require(*result>=0 && *result<vocab_size,"non-finite logits");
        req.tokens.push_back(*result);
        req.last=Clock::now();
        if(!decode) req.first=req.last;
        if(req.eos() || int(req.tokens.size())-req.input>=limit) {
            slots.release(req.id);
            req.done=true;
        }
    }
};
}
