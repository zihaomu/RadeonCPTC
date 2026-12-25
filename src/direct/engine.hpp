// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "dflash.hpp"
#include "weights.hpp"
#include "width.hpp"

namespace direct {
struct Prompt {
    int id;
    std::vector<int> tokens;
    int pos=0,input=0;
    bool done=false;
    Clock::time_point begin,first,last;
    int64_t capture_us=0,replays=0;
    int rounds=0,proposed=0,accepted=0;
    WidthPolicy policy;
    PrefixPolicy prefix;
    std::array<KernelTrial,9> trials{};
    std::array<int,9> kept{};
    int64_t draft_us=0,verify_us=0,commit_us=0;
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
// Each piece has a stable cursor. Later pieces see the state written by
// earlier pieces on this stream, including partially filled QSA groups.
__global__ void piece_steps(const Step* start,Step* steps,int span) {
    int i=threadIdx.x;
    steps[i]={start->slot,start->pos+i*span};
}

struct Runner {
    const Model& model;
    Peer* peer;
    int context,chunk,page_count;
    bool graph,bf_index;
    Stream queue;
    Arena scratch,cache;
    Allocation audit,ownership;
    Math op;
    Pool slots;
    Step* step;
    int *table,*input,*next;
    B* features;
    float *gdn,*conv,*ple_history;
    KV kv[10];
    Staging pinned;
    std::unique_ptr<ExactScreen> screen;
    std::unique_ptr<ProposalHead> proposal;
    std::unique_ptr<Predictor> predictor;
    std::unique_ptr<Heads> heads;
    std::unique_ptr<df::Draft> flash;
    std::unique_ptr<JoinTrace> join_trace;
    bool adaptive=enabled("RCPTC_ADAPTIVE");
    bool confidence=false;
    bool int8_hc=false;
    bool full_budget=enabled("RCPTC_DRAFT_BUDGET");
    bool phases=enabled("RCPTC_TRACE_PHASES");
    bool trace_width=enabled("RCPTC_TRACE_WIDTHS");
    // Width is part of a captured graph's launch shapes and copy lengths.
    std::array<Graph,9> proposer;
    std::array<std::array<Graph,9>,2> verifier;
    std::vector<Graph> graphs;

    Runner(const Model& m,int cap,int block,int requests,bool replay,bool bf16,Peer* other=nullptr,int depth=0):
        model(m),peer(other),context(cap),chunk(block),page_count((cap+page_size-1)/page_size),
        graph(replay),bf_index(bf16),
        // Large TP1 DFlash groups slice the trunk to <=1024 rows. Their
        // peak per-row storage is the local routed branch (under 160 KiB
        // with BF16 fallback). Keep separate budget for the QSA tile.
        scratch(size_t(block)*((!other && depth==7 && block>1024?192:256)<<10)+
                size_t(std::min(block,128))*((704<<10)+cap)+(4<<20)),
        cache(10*size_t(page_count)*sizeof(KVPage)+size_t(requests)*(68<<20)+KernelRegistry::input_reserve(block)),
        op(queue.s,scratch),slots(requests,cap),pinned(KernelRegistry::input_bytes(block)+4*sizeof(Step)),graphs(requests) {
        if(peer && graph && enabled("RCPTC_TRACE_JOINS")) join_trace=std::make_unique<JoinTrace>();
        int8_hc=model.layers[0].get("attn_hc_down").packed!=nullptr;
        confidence=depth==7 && enabled("RCPTC_PREFIX_WIDTH");
        full_budget=depth==7 && full_budget;
        if(depth==7 && (op.registry.fixed_width || op.registry.automatic)) {
            // Select the width before projecting draft logits. Confidence
            // shortening would otherwise mix different physical workloads.
            confidence=false;
            adaptive=true;
        }
        if(confidence || full_budget) adaptive=true;
        if(enabled("RCPTC_STUDY_OWNERS")) {
            require(!peer,"expert placement study requires unpermuted TP1");
            ownership.allocate(40*6*sizeof(unsigned long long));
            check(hipMemset(ownership.ptr,0,40*6*sizeof(unsigned long long)));
        }
        step=cache.take<Step>(4);
        table=cache.take<int>(page_count*requests);
        input=cache.take<int>(block);
        next=cache.take<int>(8);
        features=cache.take<B>(block*2048);
        gdn=cache.take<float>(requests*30*scan_size);
        conv=cache.take<float>(requests*30*3*8192);
        ple_history=cache.take<float>(requests*9*8192);
        if(enabled("RCPTC_TP_HEADS")) {
            require(peer && !model.layers[0].get("ssm_inz").packed,"TP heads require TP2 and BF16 GDN");
            heads=std::make_unique<Heads>(*peer,model,requests,page_count,depth);
        }
        if(enabled("RCPTC_HEAD_SCREEN")) {
            screen=std::make_unique<ExactScreen>(model.lm);
            if(peer) {
                OnPeer device;
                peer->worker->screen=std::make_unique<ExactScreen>(peer->worker->lm);
            }
        }
        bool q2=enabled("RCPTC_DRAFT_Q2");
        if(depth && (enabled("RCPTC_DRAFT_Q4") || q2))
            proposal=std::make_unique<ProposalHead>(model.lm,peer,q2);
        if(enabled("RCPTC_AUDIT_GREEDY")) {
            require(depth==7 && requests==1 && !heads,"greedy audit requires single-slot DFlash2 without split heads");
            audit.allocate((30*scan_size+30*conv_size+ple_size)*sizeof(float)+10*16*128*sizeof(B));
        }
        if(depth) predictor=std::make_unique<Predictor>(model,step,table,page_count,cap,depth,bf16,bool(heads));
        const int tail=depth==7?16:8;
        for(auto& group:kv)
            group={cache.take<KVPage>(page_count),table,step,cache.take<B>(requests*tail*128),page_count,0,tail};
    }
    ~Runner() {
        (void)hipStreamSynchronize(queue.s);
        if(ownership.ptr) {
            unsigned long long table[40][6];
            if(hipMemcpy(table,ownership.ptr,sizeof(table),hipMemcpyDeviceToHost)==hipSuccess)
                for(int i=0;i<40;i++) {
                    std::cerr<<"owner_layer="<<i;
                    for(auto n:table[i]) std::cerr<<' '<<n;
                    std::cerr<<'\n';
                }
        }
    }

    // The large PLE n-gram table stays in the checkpoint mapping. Prepare only
    // the 16 selected records per token, before submitting the GPU work.
    void stage(const Prompt& first,int rows,Prompt* const* batch=nullptr,int hints=0) {
        auto meta=static_cast<Step*>(pinned.host);
        auto tokens=reinterpret_cast<int*>(meta+4);
        auto z=reinterpret_cast<B*>(tokens+chunk);
        for(int r=0;r<rows;r++) {
            const auto& req=batch?*batch[r]:first;
            if(batch || !r) meta[r]={req.id,req.pos};
            int pos=req.pos+(batch?0:r);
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
        send(step,meta,sizeof(Step)*(batch?rows:1));
        if(hints) {
            require(rows==1 && !batch && hints<chunk && first.pos+1==int(first.tokens.size()),
                    "invalid draft hint staging");
            continuation(first.tokens,tokens+1,hints);
        }
        send(input,tokens,(rows+hints)*sizeof(int));
        send(features,z,rows*2048*sizeof(B));
    }
    void forward(int id,int rows,int bound,bool sample,bool seed=false,bool verify=false,Prompt* const* batch=nullptr) {
        Mark reset(scratch);
        auto s=queue.s;
        auto trial=verify?&predictor->versions:nullptr;
        op.strict=verify || batch;
        auto h=verify?predictor->verified:scratch.take<B>(rows*8192);
        auto x=scratch.take<B>(rows*2048);
        auto g=scratch.take<B>(rows*4);
        auto y=scratch.take<B>(rows*2048);
        auto out=scratch.take<float>(rows*2048);
        embed_rows<<<rows*32,256,0,s>>>(input,model.embed.data,h);
        int scan=0;
        PleProjection upcoming;
        bool pipeline=peer && peer->owned && peer->ple_pipeline && !batch && rows<=8;
        if(pipeline)
            upcoming={&model.layers[1],features,scratch.take<B>(rows*8192),scratch.take<B>(rows*2048)};
        const int span=op.registry.piece(rows,!op.strict,op.temp_weights || chunk>1024);
        const int pieces=(rows+span-1)/span;
        auto cursors=step;
        if(pieces>1) {
            cursors=scratch.take<Step>(pieces);
            piece_steps<<<1,pieces,0,s>>>(step,cursors,span);
        }
        const bool join=op.fuse_hc && (rows==1 || op.strict);
        for(int i=0;i<40;i++) {
            const auto& l=model.layers[i];
            // Within one layer the recurrent trunk advances in prompt order.
            // Keep the FFN inputs from all pieces live until the grouped MoE.
            for(int base=0;base<rows;base+=span) {
                const int count=std::min(rows-base,span);
                const int limit=bound-(rows-base-count);
                auto cursor=cursors+base/span;
                auto hp=h+base*8192;
                auto xp=x+base*2048;
                auto yp=y+base*2048;
                auto gp=g+base*4;
                const int sequences=batch?count:1, length=batch?1:count;
                if(i==1) for(int j=0;j<sequences;j++)
                    ple(op,l,cursor+j,ple_history,features+(base+j)*2048,hp+j*8192,length,trial,pipeline?&upcoming:nullptr);
                hc(op,l,"attn_",hp,xp,gp,count);
                if(flash && (seed || verify) && i>=20 && i%4==0)
                    df::tap<<<count*8,256,0,s>>>(xp,flash->taps+base*10240,(i-20)/4);
                for(int j=0;j<sequences;j++) {
                    if(i%4==3) {
                        KV view=kv[i/4];
                        view.step=cursor+j;
                        attention(op,l,view,xp+j*2048,yp+j*2048,length,limit,bf_index,false,heads.get(),i/4);
                    } else {
                        int slot=batch?batch[j]->id:id;
                        auto history=conv+scan*graphs.size()*conv_size;
                        auto state=gdn+(slot*30+scan)*scan_size;
                        if(heads) heads->run(op,l,slot,scan,history,state,xp+j*2048,yp+j*2048,length,trial);
                        else recurrent(op,l,cursor+j,history,state,xp+j*2048,yp+j*2048,length,trial,scan);
                    }
                }
                if(join || op.registry.hc(count))
                    hc(op,l,"ffn_",hp,xp,gp,count,hp,yp);
                else {
                    inject<<<count*32,256,0,s>>>(hp,gp,yp);
                    hc(op,l,"ffn_",hp,xp,gp,count);
                }
            }
            if(i%4!=3) ++scan;
            auto study=ownership.ptr?static_cast<unsigned long long*>(ownership.ptr)+6*i:nullptr;
            moe(op,l,x,out,rows,peer,join?h:nullptr,join?g:nullptr,pipeline && !i?&upcoming:nullptr,study,span);
            if(!join) inject<<<rows*32,256,0,s>>>(h,g,out);
        }
        // Never write more than one revolution of the draft ring at once.
        if(seed && flash) {
            for(int b=0;b<rows;b+=span) flash->seed(op,cursors+b/span,std::min(rows-b,span),b);
        }
        else if(seed) predictor->seed(op,h,input,rows,bound==rows);
        if(sample) sample_rows(op,model.final,model.lm,op.strict?h:h+(rows-1)*8192,next,op.strict?rows:1,peer,screen.get());
        op.strict=false;
        check(hipGetLastError());
    }
    Prompt admit(std::vector<int> ids,int limit,int source=-1,int shared=0) {
        require(!ids.empty() && limit>0 && ids.size()<=size_t(context) &&
                ids.size()+limit-1<=size_t(context),"request exceeds context");
        for(int id:ids) require(id>=0 && id<vocab_size,"invalid token ID");
        int slot=slots.acquire();
        Prompt req{};
        req.id=slot;
        req.input=int(ids.size());
        req.tokens=std::move(ids);
        req.begin=Clock::now();
        if(shared) slots.share(slot,source,shared);
        const auto& pages=slots.extend(slot,req.input+limit-1);
        check(hipMemcpyAsync(table+slot*page_count,pages.data(),pages.size()*sizeof(int),
                             hipMemcpyHostToDevice,queue.s));
        if(heads) heads->admit(slot,pages);
        // Stale KV is unreachable through the current position and tail count.
        // Recurrent state, unlike paged KV, must be explicitly cleared.
        check(hipMemsetAsync(gdn+slot*30*scan_size,0,30*scan_size*sizeof(float),queue.s));
        for(int i=0;i<30;i++) check(hipMemsetAsync(conv+(i*graphs.size()+slot)*3*8192,0,
            3*8192*sizeof(float),queue.s));
        check(hipMemsetAsync(ple_history+slot*9*8192,0,9*8192*sizeof(float),queue.s));
        return req;
    }
    template<class F> void execute(Graph& g,Prompt& req,F body) {
        if(!graph) { body();return; }
        if(!g.tail.ready()) {
            queue.wait();
            auto start=Clock::now();
            Graph::Builder builder(g,queue.s);
            if(peer) peer->recording=&builder;
            try {
                body();
                builder.finish();
            } catch(...) {
                if(peer) peer->recording=nullptr;
                throw;
            }
            if(peer) peer->recording=nullptr;
            req.capture_us+=elapsed(start,Clock::now());
        }
        g.replay(queue.s,peer,join_trace.get());
        ++req.replays;
    }

    int speculate(Prompt& req,int limit,int n) {
        auto t0=phases?Clock::now():Clock::time_point{};
        auto initial_capture=req.capture_us;
        auto& d=*predictor;
        require(n>1 && n<=d.depth+1,"bad speculative width");
        auto s=queue.s;
        stage(req,1,nullptr,flash && flash->lookup?n-1:0);
        execute(proposer[n],req,[&]{
            if(flash) flash->propose(op,step,input,model,d.drafts,proposal.get(),n-1,confidence);
            else d.propose(op,input,peer,proposal.get(),n-1);
        });
        auto result=static_cast<int*>(pinned.host);
        int proposed=n-1;
        check(hipMemcpyAsync(result,d.drafts,proposed*(confidence?2:1)*sizeof(int),hipMemcpyDeviceToHost,s));
        queue.wait();
        auto t1=phases?Clock::now():Clock::time_point{};
        auto draft_capture=req.capture_us;
        std::array<int,7> scores{};
        req.prefix.head_rows+=proposed;
        if(confidence) {
            std::copy_n(result+proposed,proposed,scores.begin());
            if(n==8 && !full_budget) {
                n=req.prefix.select(req.policy,scores.data());
                if(n==4) ++req.prefix.shortened;
            }
        }
        auto start=req.tokens.size();
        for(int i=0;i<n-1;i++) {
            require(result[i]>=0 && result[i]<vocab_size,"non-finite draft logits");
            req.tokens.push_back(result[i]);
        }
        stage(req,n);
        const bool tune=op.registry.trial(n,!peer || peer->local_span,int8_hc);
        const bool variant=tune && req.trials[n].select();
        auto started=tune?Clock::now():Clock::time_point{};
        execute(verifier[variant][n],req,[&]{
            KernelScope scope(op.registry,variant);
            forward(req.id,n,context,true,false,true);
        });
        check(hipMemcpyAsync(result,next,n*sizeof(int),hipMemcpyDeviceToHost,s));
        queue.wait();
        auto t2=(phases || tune)?Clock::now():Clock::time_point{};
        if(tune) req.trials[n].observe(variant,elapsed(started,t2)-(req.capture_us-draft_capture));
        if(join_trace) join_trace->report(n);
        int keep=0;
        bool end=false;
        for(int i=0;i<n;i++) {
            int id=result[i];
            require(id>=0 && id<vocab_size,"non-finite target logits");
            ++keep;
            bool accepted=i<n-1 && id==req.tokens[start+i];
            if(confidence && i<n-1) req.prefix.learn(i,scores[i],accepted);
            req.accepted+=accepted;
            end=id==248044 || id==248046;
            if(end || !accepted) break;
        }
        if(flash && flash->examples) flash->label(result,std::min(keep,n-1),req.rounds);
        req.tokens.resize(start);
        req.tokens.insert(req.tokens.end(),result,result+keep);
        req.rounds++;
        req.proposed+=n-1;
        req.pos+=keep;
        d.commit(op,input,keep,gdn,conv,ple_history);
        if(heads) heads->commit(keep);
        if(flash) flash->seed(op,step,keep);
        check(hipGetLastError());
        queue.wait();
        req.last=Clock::now();
        if(phases) {
            req.draft_us+=elapsed(t0,t1)-(draft_capture-initial_capture);
            req.verify_us+=elapsed(t1,t2)-(req.capture_us-draft_capture);
            req.commit_us+=elapsed(t2,req.last);
        }
        if(end || int(req.tokens.size())-req.input>=limit) {
            req.done=true;
        }
        return n;
    }
    void decode_batch(Prompt* const* prompts,int n) {
        stage(*prompts[0],n,prompts);
        forward(0,n,context,true,false,false,prompts);
        int ids[4];
        check(hipMemcpyAsync(ids,next,sizeof(int)*n,hipMemcpyDeviceToHost,queue.s));
        queue.wait();
        for(int i=0;i<n;i++) require(ids[i]>=0 && ids[i]<vocab_size,"non-finite batch logits");
        for(int i=0;i<n;i++) {
            auto& p=*prompts[i];
            p.tokens.push_back(ids[i]);
            ++p.pos;
            p.last=Clock::now();
        }
    }

    // Only the prompt suffix changes after prefill. Each decode writes new
    // KV positions, never the prefix. Save recurrent state and the raw key
    // rings needed to finish partially filled index groups. One slot only.
    void audit_state(bool save) {
        size_t offset=0;
        auto transfer=[&](void* device,size_t bytes) {
            auto copy=static_cast<U*>(audit.ptr)+offset;
            check(hipMemcpyAsync(save?copy:device,save?device:copy,bytes,hipMemcpyDeviceToDevice,queue.s));
            offset+=bytes;
        };
        transfer(gdn,30*scan_size*sizeof(float));
        transfer(conv,30*conv_size*sizeof(float));
        transfer(ple_history,ple_size*sizeof(float));
        for(auto& group:kv) transfer(group.tail,group.tail_size*128*sizeof(B));
        queue.wait();
    }
    void check_suffix(const Prompt& req) {
        auto start=Clock::now();
        audit_state(false);
        Prompt oracle{};
        oracle.id=req.id;
        oracle.pos=oracle.input=req.input;
        oracle.tokens.assign(req.tokens.begin(),req.tokens.begin()+req.input+1);
        auto id=static_cast<int*>(pinned.host);
        while(oracle.tokens.size()<req.tokens.size()) {
            require(!oracle.eos(),"early greedy EOS");
            stage(oracle,1);
            forward(oracle.id,1,oracle.pos+1,true);
            check(hipMemcpyAsync(id,next,sizeof(int),hipMemcpyDeviceToHost,queue.s));
            queue.wait();
            if(*id!=req.tokens[oracle.tokens.size()])
                throw std::runtime_error("greedy mismatch at generated ID "+
                    std::to_string(oracle.tokens.size()-req.input+1));
            oracle.tokens.push_back(*id);
            ++oracle.pos;
        }
        std::cerr<<"greedy_suffix_ids="<<oracle.pos-oracle.input
                 <<" audit_us="<<elapsed(start,Clock::now())<<'\n';
    }
    void advance(Prompt& req,int limit,int budget) {
        bool decode=req.pos>=req.input;
        int rows=decode?1:std::min(budget,req.input-req.pos);
        bool sample=req.pos+rows>=req.input;
        bool track=decode && predictor && (adaptive || trace_width || phases);
        auto begin=track?Clock::now():Clock::time_point{};
        size_t before=req.tokens.size();
        auto captured=req.capture_us;
        auto observe=[&](int width) {
            if(audit.ptr) {
                if(!decode && sample && !req.done) audit_state(true);
                if(decode && req.done) check_suffix(req);
            }
            if(!track) return;
            auto us=elapsed(begin,req.last)-(req.capture_us-captured);
            req.policy.observe(width,int(req.tokens.size()-before),us);
            if(trace_width || phases) ++req.kept[req.tokens.size()-before];
            if(req.done && (trace_width || phases)) {
                std::cerr<<"draft_rows="<<req.prefix.head_rows<<" shortened="<<req.prefix.shortened<<" counts=";
                for(int k=1;k<=8;k++) std::cerr<<(k==1?"":",")<<req.kept[k];
                if(phases) std::cerr<<" draft_us="<<req.draft_us<<" verify_us="<<req.verify_us
                                    <<" commit_us="<<req.commit_us;
                std::cerr<<'\n';
            }
            if(req.done && trace_width) {
                for(int w=1;w<=8;w++) {
                    auto& t=req.policy.stats[w];
                    if(op.registry.automatic) for(int i=0;i<2;i++) {
                        auto& arm=req.trials[w].variants[i];
                        if(arm.calls) std::cerr<<"kernel_width="<<w<<" variant="<<i<<" calls="<<arm.calls
                                              <<" ewma_us="<<arm.us<<'\n';
                    }
                    if(t.calls) std::cerr<<"verify_width="<<w<<" calls="<<t.calls
                                         <<" tokens="<<t.tokens<<" us="<<t.us<<'\n';
                }
            }
        };
        if(decode && predictor) {
            int remaining=limit-(int(before)-req.input);
            int cap=predictor->depth+1;
            int width=op.registry.fixed_width?PrefixPolicy::fixed_budget(op.registry.fixed_width,remaining):
                (flash && op.registry.automatic && !full_budget)?req.policy.choose(cap,remaining,true):
                (confidence || full_budget)?PrefixPolicy::budget(remaining):
                adaptive?req.policy.choose(cap,remaining):(remaining>=cap?cap:1);
            if(width>1) {
                int verified=speculate(req,limit,width);
                observe(verified);
                return;
            }
        }
        stage(req,rows);
        if(graph && decode)
            execute(graphs.at(req.id),req,[&]{forward(req.id,1,context,true,predictor && adaptive);});
        else forward(req.id,rows,req.pos+rows,sample,predictor && (!decode || adaptive));
        auto result=static_cast<int*>(pinned.host);
        if(sample) check(hipMemcpyAsync(result,next,sizeof(int),hipMemcpyDeviceToHost,queue.s));
        queue.wait();
        if(join_trace) join_trace->report(1);
        req.pos+=rows;
        if(!sample) return;
        require(*result>=0 && *result<vocab_size,"non-finite logits");
        req.tokens.push_back(*result);
        req.last=Clock::now();
        if(!decode) req.first=req.last;
        if(req.eos() || int(req.tokens.size())-req.input>=limit) {
            req.done=true;
        }
        observe(1);
    }
};
}
