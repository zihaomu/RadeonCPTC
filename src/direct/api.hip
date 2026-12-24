// SPDX-License-Identifier: Apache-2.0
#include "radeoncptc/direct.h"
#include "engine.hpp"
#include <cstdio>
#include <optional>

using namespace direct;
namespace {
thread_local char error_text[512];
struct Request {
    Prompt prompt;
    uint64_t handle;
    int limit;
};
int fail(const char* why,int code=RC_INVALID) {
    std::snprintf(error_text,sizeof(error_text),"%s",why);
    return code;
}
}
struct rcptc_engine {
    rc_config cfg;
    rcptc::Rad file;
    std::unique_ptr<Peer> peer;
    Arena weights{size_t(23)<<30};
    Model model;
    Allocation temporary;
    std::unique_ptr<Runner> run;
    std::array<std::optional<Request>,16> live;
    uint64_t generation=0;
    bool failed=false;
    rcptc_engine(const char* path,rc_config c):cfg(c),file(path) {
        if(c.tp==2) peer=std::make_unique<Peer>(c.chunk*8);
        Loader loader(file,weights,peer.get());
        loader.load(model);
        if(c.mtp) loader.load_predictor(model);
        run=std::make_unique<Runner>(model,c.context,c.chunk,c.slots,c.graph,c.bf16_index,peer.get(),c.mtp);
        if(!peer && !c.packed && c.chunk>=256) {
            size_t remaining,total;
            check(hipMemGetInfo(&remaining,&total));
            if(remaining>=(size_t(1)<<30)) {
                temporary.allocate(size_t(512)<<20);
                run->op.temp_weights=static_cast<I*>(temporary.ptr);
            }
        }
    }
    uint32_t batch() const { return std::min({cfg.slots,cfg.chunk,4u}); }
    Request* get(uint64_t handle) {
        auto& v=live[handle&15];
        return v && v->handle==handle? &*v:nullptr;
    }
    void wait() {
        run->queue.wait();
        if(peer) peer->worker->stream.wait();
    }
    ~rcptc_engine() {
        if(run) (void)hipStreamSynchronize(run->queue.s);
        if(peer) {OnPeer device;(void)hipStreamSynchronize(peer->worker->stream.s);}
    }
};
namespace {
template<class F> int guarded(rcptc_engine* e,F fn) {
    if(!e) return fail("null engine");
    if(e->failed) return fail("engine quarantined",RC_FATAL);
    try {return fn();}
    catch(const std::exception& ex) {e->failed=true;return fail(ex.what(),RC_FATAL);}
    catch(...) {e->failed=true;return fail("device execution failed",RC_FATAL);}
}
}
extern "C" const char* rc_direct_error() {return error_text;}
extern "C" int rc_direct_open(const char* path,const rc_config* cfg,rcptc_engine** out) try {
    if(!out) return fail("output required");
    *out=nullptr;
    if(!path || !cfg || cfg->abi!=RC_ABI || cfg->size!=sizeof(*cfg)) return fail("invalid ABI");
    auto c=*cfg;
    if(!c.context || c.context>262144 || !c.chunk || c.chunk>1024 || !c.slots || c.slots>16 ||
       !c.tp || c.tp>2 || c.mtp>3 || c.graph>1 || c.bf16_index>1 || c.packed>1 ||
       (c.mtp && (c.slots!=1 || c.chunk<=c.mtp)) || (c.tp==2 && (c.graph || c.packed)))
        return fail("unsupported Direct configuration");
    check(hipSetDevice(0));
    hipDeviceProp_t prop{};
    check(hipGetDeviceProperties(&prop,0));
    require(std::string_view(prop.gcnArchName).substr(0,7)=="gfx1201","gfx1201 required");
    *out=new rcptc_engine(path,c);
    return RC_OK;
} catch(const std::exception& ex) {return fail(ex.what(),RC_FATAL);}
catch(...) {return fail("engine creation failed",RC_FATAL);}

extern "C" int rc_direct_capacity(rcptc_engine* e,rc_capacity* out) {
    return guarded(e,[&]() -> int {
        if(!out) return fail("output required");
        auto p=e->peer.get();
        *out={e->weights.used,p?p->worker->weights.used:0,e->temporary.ptr?536870912u:0u,
              p?uint64_t(p->calls):0,p?uint64_t(p->bytes):0,
              uint32_t(e->run->slots.available()),e->cfg.slots,page_size,e->batch()};
        for(auto& v:e->live) if(v) --out->free_slots;
        return RC_OK;
    });
}
extern "C" int rc_direct_admit(rcptc_engine* e,const uint32_t* ids,uint32_t n,uint32_t limit,uint64_t* out) {
    return guarded(e,[&]() -> int {
        if(!ids || !out || !n || !limit || uint64_t(n)+limit-1>e->cfg.context)
            return fail("request exceeds context or invalid buffer");
        for(uint32_t i=0;i<n;i++) if(ids[i]>=vocab_size) return fail("invalid token ID");
        rc_capacity cap{};
        if(rc_direct_capacity(e,&cap)!=RC_OK) return RC_FATAL;
        if(!cap.free_slots || !e->run->slots.has_space(n+limit-1)) return fail("capacity unavailable",RC_FULL);
        auto req=e->run->admit(std::vector<int>(ids,ids+n),int(limit));
        auto slot=req.id;
        *out=(++e->generation<<4)|slot;
        e->live[slot].emplace(Request{std::move(req),*out,int(limit)});
        return RC_OK;
    });
}

extern "C" int rc_direct_step(rcptc_engine* e,const rc_work* items,uint32_t n,rc_result* out,uint32_t cap) {
    return guarded(e,[&]() -> int {
        if(!items || !out || !n || n>e->batch() || cap<n)
            return fail("invalid batch size or result capacity");
        Prompt* prompts[4];
        size_t sizes[4];
        unsigned seen=0;
        for(unsigned i=0;i<n;i++) {
            const auto& w=items[i];
            auto q=e->get(w.handle);
            if(!q || q->prompt.done || uint32_t(q->prompt.pos)!=w.position || !w.rows || w.rows>e->cfg.chunk)
                return fail("stale handle, finished request or invalid step");
            auto& p=q->prompt;
            if(seen&(1u<<p.id)) return fail("duplicate slot");
            if(n>1 && (p.pos<p.input || w.rows!=1)) return fail("only decode rows can be fused");
            seen|=1u<<p.id;
            sizes[i]=p.tokens.size();
            prompts[i]=&p;
        }
        if(n==1) e->run->advance(*prompts[0],e->get(items[0].handle)->limit,items[0].rows);
        else e->run->decode_batch(prompts,n);
        for(unsigned i=0;i<n;i++) {
            auto& p=*prompts[i];
            const auto& w=items[i];
            size_t before=sizes[i];
            if(n>1) p.done=p.eos() || int(p.tokens.size())-p.input>=e->get(w.handle)->limit;
            out[i]={};
            out[i].handle=w.handle;
            out[i].position=p.pos;
            out[i].count=p.tokens.size()-before;
            std::copy(p.tokens.begin()+before,p.tokens.end(),out[i].ids);
            out[i].done=p.done;
            out[i].eos=p.done && p.eos();
            if(p.tokens.size()>size_t(p.input)) {
                out[i].first_us=elapsed(p.begin,p.first);
                out[i].last_us=elapsed(p.begin,p.last);
            }
            out[i].capture_us=p.capture_us;
            out[i].replays=p.replays;
            out[i].rounds=p.rounds;
            out[i].proposed=p.proposed;
            out[i].accepted=p.accepted;
        }
        return RC_OK;
    });
}
extern "C" int rc_direct_retire(rcptc_engine* e,uint64_t handle) {
    return guarded(e,[&]() -> int {
        if(!e->get(handle)) return fail("stale handle");
        e->wait();
        e->run->slots.release(int(handle&15));
        e->live[handle&15].reset();
        return RC_OK;
    });
}
extern "C" int rc_direct_drain(rcptc_engine* e) {
    return guarded(e,[&]() -> int {e->wait();return RC_OK;});
}
extern "C" void rc_direct_close(rcptc_engine* e) {delete e;}
