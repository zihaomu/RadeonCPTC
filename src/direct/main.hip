// SPDX-License-Identifier: Apache-2.0
#include "engine.hpp"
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
void report(const Prompt& req) {
    std::cout<<"{\"input_tokens\":"<<req.input<<",\"ids\":[";
    for(size_t i=req.input;i<req.tokens.size();i++)
        std::cout<<(i==size_t(req.input)?"":",")<<req.tokens[i];
    std::cout<<"],\"stop\":\""<<(req.eos()?"eos":"length")<<"\",\"prefill_us\":"
        <<elapsed(req.begin,req.first)<<",\"decode_us\":"<<elapsed(req.first,req.last)
        <<",\"slot\":"<<req.id<<",\"capture_us\":"<<req.capture_us
        <<",\"replays\":"<<req.replays<<",\"rounds\":"<<req.rounds
        <<",\"proposed\":"<<req.proposed<<",\"accepted\":"<<req.accepted<<"}"<<std::endl;
}
}
int main(int argc,char** argv) try {
    if(argc<2 || std::string_view(argv[1])=="--help") {
        std::cerr<<"rcptc-direct MODEL [--context N] [--chunk N] [--max-new N] "
                   "[--slots N] [--tp 1|2] [--mtp 0..3] [--packed-prefill] [--graph] [--bf16-index]\n"
                   "One space-separated prompt of token IDs per line. Replies in input order.\n";
        return argc<2?1:0;
    }
    int limit=32,context=8192,chunk=256,slots=1,tp=1,depth=0;
    bool graph=false,index=false,packed=false;
    for(int i=2;i<argc;i++) {
        std::string_view key(argv[i]);
        if(key=="--packed-prefill") packed=true;
        else if(key=="--graph") graph=true;
        else if(key=="--bf16-index") index=true;
        else {
            require(i+1<argc,"missing option value");
            if(key=="--max-new") limit=number(argv[++i],1,262144);
            else if(key=="--context") context=number(argv[++i],1,262144);
            else if(key=="--chunk") chunk=number(argv[++i],1,1024);
            else if(key=="--mtp") depth=number(argv[++i],0,3);
            else if(key=="--tp") tp=number(argv[++i],1,2);
            else if(key=="--slots") slots=number(argv[++i],1,16);
            else throw std::invalid_argument("unknown option");
        }
    }
    require(limit<=context,"invalid output limit");
    require(!depth || (slots==1 && chunk>depth),"MTP requires one slot and chunk > depth");
    require(tp==1 || !packed,"--packed-prefill only applies to TP1");
    require(tp==1 || !graph,"TP2 uses two explicit streams. Omit --graph");
    hipDeviceProp_t prop{};
    check(hipGetDeviceProperties(&prop,0));
    require(std::string_view(prop.gcnArchName).substr(0,7)=="gfx1201","gfx1201 required");
    auto start=Clock::now();
    rcptc::Rad file(argv[1]);
    auto peer=tp==2?std::make_unique<Peer>(chunk*8):nullptr;
    Arena weights(size_t(23)<<30);
    Model model;
    {
        Loader loader(file,weights,peer.get());
        loader.load(model);
        if(depth) loader.load_predictor(model);
    }
    Allocation temp_weights;
    Runner runner(model,context,chunk,slots,graph,index,peer.get(),depth);
    if(!peer && !packed && chunk>=256) {
        size_t available,total;
        check(hipMemGetInfo(&available,&total));
        // Leave headroom for rocBLAS and the first graph instantiation.
        if(available>=(size_t(1)<<30)) {
            temp_weights.allocate(size_t(512)<<20);
            runner.op.temp_weights=static_cast<I*>(temp_weights.ptr);
        }
    }
    std::cerr<<"loaded_us="<<elapsed(start,Clock::now())<<" weight_bytes="<<weights.used
             <<" prefill_scratch="<<(temp_weights.ptr?536870912:0)<<" mtp="<<depth<<" tp="<<tp<<" peer_weight_bytes="<<(peer?peer->worker->weights.used:0)
             <<" context="<<context<<" slots="<<slots<<" graph="<<graph
             <<" bf16_index="<<index<<std::endl;
    // Offline round-robin scheduling. Reserve the worst-case page count per
    // admission. Retire in input order with bounded buffering for slow heads.
    std::deque<Prompt> queue;
    std::vector<int> pending;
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
            if(!runner.slots.has_space(int(pending.size())+limit-1)) break;
            queue.push_back(runner.admit(std::move(pending),limit));
            pending.clear();
            ++active;
        }
        if(!active) break;
        for(auto& req:queue) if(!req.done) {
            runner.advance(req,limit);
            if(req.done) --active;
        }
        while(!queue.empty() && queue.front().done) {
            report(queue.front());
            queue.pop_front();
        }
    }
    if(peer) std::cerr<<"peer_projections="<<peer->calls<<" peer_bytes="<<peer->bytes<<std::endl;
    return 0;
} catch(const std::exception& e) {
    std::cerr<<e.what()<<std::endl;
    return 1;
}
