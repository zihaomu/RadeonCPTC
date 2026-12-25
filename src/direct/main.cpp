// SPDX-License-Identifier: Apache-2.0
#include <sys/resource.h>
#include "radeoncptc/direct.h"
#include "pool.hpp"
#include <vector>
#include <chrono>
#include <iostream>
#include <memory>
#include <charconv>
#include <sstream>
#include <deque>
using namespace direct;
namespace {
int number(std::string_view text,int lo,int hi) {
    int value;
    auto end=text.data()+text.size();
    auto r=std::from_chars(text.data(),end,value);
    if(r.ec!=std::errc{} || r.ptr!=end || value<lo || value>hi)
        throw std::invalid_argument("invalid integer or out of range");
    return value;
}
constexpr int vocab_size=248320;
struct Prompt {
    uint64_t handle;
    size_t input;
    rc_result8 last{};
    std::vector<uint32_t> tokens;
};
void ensure(int status) {
    if(status!=RC_OK) throw std::runtime_error(rc_direct_error());
}
void report(const Prompt& req) {
    auto& r=req.last;
    std::cout<<"{\"input_tokens\":"<<req.input<<",\"ids\":[";
    for(size_t i=0;i<req.tokens.size();i++) std::cout<<(i?",":"")<<req.tokens[i];
    std::cout<<"],\"stop\":\""<<(r.eos?"eos":"length")<<"\",\"prefill_us\":"
        <<r.first_us<<",\"decode_us\":"<<(r.last_us-r.first_us)
        <<",\"slot\":"<<(req.handle&15)<<",\"capture_us\":"<<r.capture_us
        <<",\"replays\":"<<r.replays<<",\"rounds\":"<<r.rounds
        <<",\"proposed\":"<<r.proposed<<",\"accepted\":"<<r.accepted<<"}"<<std::endl;
}
}
int main(int argc,char** argv) try {
    if(argc<2 || std::string_view(argv[1])=="--help") {
        std::cerr<<"rcptc-direct MODEL [--context N] [--chunk N] [--max-new N] "
                   "[--slots N] [--tp 1|2] [--mtp 0..3 | --dflash2 PACK] [--packed-prefill] [--graph] [--bf16-index] [--progress]\n"
                   "One space-separated prompt of token IDs per line. Replies in input order.\n";
        return argc<2?1:0;
    }
    int limit=32,context=8192,chunk=256,slots=1,tp=1,depth=0;
    const char* draft=nullptr;
    bool graph=false,index=false,packed=false,progress=false;
    for(int i=2;i<argc;i++) {
        std::string_view key(argv[i]);
        if(key=="--progress") progress=true;
        else if(key=="--packed-prefill") packed=true;
        else if(key=="--graph") graph=true;
        else if(key=="--bf16-index") index=true;
        else {
            require(i+1<argc,"missing option value");
            if(key=="--max-new") limit=number(argv[++i],1,262144);
            else if(key=="--context") context=number(argv[++i],1,RC_DIRECT_MAX_CONTEXT);
            else if(key=="--chunk") chunk=number(argv[++i],1,4096);
            else if(key=="--dflash2") draft=argv[++i];
            else if(key=="--mtp") depth=number(argv[++i],0,3);
            else if(key=="--tp") tp=number(argv[++i],1,2);
            else if(key=="--slots") slots=number(argv[++i],1,16);
            else throw std::invalid_argument("unknown option");
        }
    }
    require(limit<=context,"invalid output limit");
    require(!depth || (slots==1 && chunk>depth),"MTP requires one slot and chunk > depth");
    require(tp==1 || !packed,"--packed-prefill only applies to TP1");
    using Clock=std::chrono::steady_clock;
    auto start=Clock::now();
    rc_config config{RC_ABI,sizeof(rc_config),uint32_t(context),uint32_t(chunk),uint32_t(slots),
                     uint32_t(tp),uint32_t(depth),graph,index,packed};
    rcptc_engine* engine=nullptr;
    ensure(draft?rc_direct_open_dflash2(argv[1],&config,draft,&engine):rc_direct_open(argv[1],&config,&engine));
    std::unique_ptr<rcptc_engine,decltype(&rc_direct_close)> owner(engine,rc_direct_close);
    rc_capacity capacity;
    ensure(rc_direct_capacity(engine,&capacity));
    rusage loaded_usage{};
    getrusage(RUSAGE_SELF,&loaded_usage);
    auto loaded=std::chrono::duration_cast<std::chrono::microseconds>(Clock::now()-start).count();
    std::cerr<<"loaded_us="<<loaded<<" weight_bytes="<<capacity.weights
             <<" prefill_scratch="<<capacity.temporary<<" dflash2="<<bool(draft)<<" mtp="<<depth<<" tp="<<tp<<" peer_weight_bytes="<<capacity.peer_weights
             <<" context="<<context<<" slots="<<slots<<" graph="<<graph
             <<" bf16_index="<<index<<std::endl;
    // Offline round-robin scheduling. Reserve the worst-case page count per
    // admission. Retire in input order with bounded buffering for slow heads.
    std::deque<Prompt> queue;
    std::vector<uint32_t> pending;
    int active=0;
    bool eof=false;
    while(true) {
        while(active<slots && queue.size()<size_t(2*slots) && !eof) {
            if(pending.empty()) {
                std::string line,field;
                if(!std::getline(std::cin,line)) {eof=true;break;}
                std::istringstream row(line);
                while(row>>field) {
                    require(int(pending.size())<context,"too many tokens");
                    pending.push_back(number(field,0,vocab_size-1));
                }
                require(!pending.empty(),"empty request");
            }
            uint64_t handle=0;
            auto status=rc_direct_admit(engine,pending.data(),pending.size(),limit,&handle);
            if(status==RC_FULL) break;
            ensure(status);
            queue.push_back(Prompt{handle,pending.size(),{}, {}});
            pending.clear();
            ++active;
        }
        if(!active) break;
        for(auto& req:queue) if(!req.last.done) {
            rc_work w{req.handle,req.last.position,uint32_t(chunk)};
            ensure(rc_direct_step8(engine,&w,1,&req.last,1));
            if(progress && w.position<req.input && (req.last.position/32768!=w.position/32768 ||
                                                      req.last.position==req.input))
                std::cerr<<"prefill_position="<<req.last.position<<" input="<<req.input
                         <<" elapsed_ms="<<std::chrono::duration_cast<std::chrono::milliseconds>(
                               Clock::now()-start).count()-loaded/1000<<'\n';
            req.tokens.insert(req.tokens.end(),req.last.ids,req.last.ids+req.last.count);
            if(req.last.done) {
                ensure(rc_direct_retire(engine,req.handle));
                --active;
            }
        }
        while(!queue.empty() && queue.front().last.done) {
            report(queue.front());
            queue.pop_front();
        }
    }
    ensure(rc_direct_capacity(engine,&capacity));
    rusage usage{};
    getrusage(RUSAGE_SELF,&usage);
    std::cerr<<"run_minor_faults="<<usage.ru_minflt-loaded_usage.ru_minflt
             <<" run_major_faults="<<usage.ru_majflt-loaded_usage.ru_majflt<<std::endl;
    if(tp==2) std::cerr<<"peer_projections="<<capacity.peer_calls<<" peer_bytes="<<capacity.peer_bytes<<std::endl;
    return 0;
} catch(const std::exception& e) {
    std::cerr<<e.what()<<std::endl;
    return 1;
}
