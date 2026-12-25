// SPDX-License-Identifier: Apache-2.0
#include "radeoncptc/direct.h"
#include "engine.hpp"
#include "ple_table.hpp"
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
    PleTable ple;
    std::unique_ptr<Peer> peer;
    Arena weights{size_t(23)<<30};
    Model model;
    Allocation temporary;
    static constexpr size_t prefill_bytes=size_t(512)<<20;
    size_t weight_bytes=0;
    std::unique_ptr<Arena> quant;
    std::unique_ptr<Runner> run;
    std::array<std::optional<Request>,16> live;
    uint64_t generation=0;
    bool failed=false;
    rcptc_engine(const char* path,rc_config c,const char* draft):cfg(c),file(path) {
        if(c.tp==2) peer=std::make_unique<Peer>(c.chunk*8);
        {
            // Release the 600 MiB conversion workspace before reserving KV,
            // prefill scratch and draft weights. No runtime tensor owns it.
            Loader loader(file,weights,peer.get());
            loader.load(model);
            if(c.mtp && !draft) loader.load_predictor(model);
            check(hipStreamSynchronize(nullptr));
        }
        ple.prepare(model.table);
        quant=prepare_dense(model,peer.get());
        run=std::make_unique<Runner>(model,c.context,c.chunk,c.slots,c.graph,c.bf16_index,peer.get(),c.mtp);
        if(draft) run->flash=std::make_unique<df::Draft>(draft,c.chunk,model,peer.get(),bool(run->proposal));
        weight_bytes=weights.used;
        if(!peer && !c.packed && c.chunk>=256) {
            // Loading is complete. Reserve a disjoint aligned region for
            // unpacking experts, even if the KV allocation filled the device.
            if(enabled("RCPTC_ARENA_PREFILL") &&
               weights.used<=weights.capacity-prefill_bytes) {
                run->op.temp_weights=weights.take<I>(prefill_bytes);
                return;
            }
            size_t remaining,total;
            check(hipMemGetInfo(&remaining,&total));
            if(remaining>=(size_t(1)<<30)) {
                temporary.allocate(prefill_bytes);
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
        if(peer) {
            OnPeer device;
            peer->worker->stream.wait();
        }
    }
    ~rcptc_engine() {
        if(run) (void)hipStreamSynchronize(run->queue.s);
        if(peer && hipSetDevice(1)==hipSuccess) {
            (void)hipStreamSynchronize(peer->worker->stream.s);
            (void)hipSetDevice(0);
        }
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
static int open_model(const char* path,const rc_config* cfg,rcptc_engine** out,const char* draft) try {
    if(!out) return fail("output required");
    *out=nullptr;
    if(!path || !cfg || cfg->abi!=RC_ABI || cfg->size!=sizeof(*cfg)) return fail("invalid ABI");
    auto c=*cfg;
    if(!c.context || c.context>RC_DIRECT_MAX_CONTEXT || !c.chunk || c.chunk>4096 || !c.slots || c.slots>16 ||
       !c.tp || c.tp>2 || c.mtp>3 || c.graph>1 || c.bf16_index>1 || c.packed>1 ||
       (c.mtp && (c.slots!=1 || c.chunk<=c.mtp)) || (c.tp==2 && c.packed))
        return fail("unsupported Direct configuration");
    KernelRegistry registry;
    try {registry=KernelRegistry::environment();}
    catch(const std::exception& ex) {return fail(ex.what());}
    if(c.chunk>1024 && !registry.trunk && !registry.automatic)
        return fail("large MoE chunks require RCPTC_TRUNK_ROWS or RCPTC_REGISTRY=auto");
    if(registry.fixed_width && !draft) return fail("fixed verification width requires DFlash2");
    if(draft) {
        if(!*draft || c.mtp || c.slots!=1 || c.chunk<8) return fail("DFlash2 requires one slot, no MTP and chunk >= 8");
        c.mtp=7;
    }
    check(hipSetDevice(0));
    hipDeviceProp_t prop{};
    check(hipGetDeviceProperties(&prop,0));
    require(std::string_view(prop.gcnArchName).substr(0,7)=="gfx1201","gfx1201 required");
    *out=new rcptc_engine(path,c,draft);
    return RC_OK;
} catch(const std::exception& ex) {return fail(ex.what(),RC_FATAL);}
catch(...) {return fail("engine creation failed",RC_FATAL);}

extern "C" int rc_direct_open(const char* path,const rc_config* cfg,rcptc_engine** out) {
    return open_model(path,cfg,out,nullptr);
}
extern "C" int rc_direct_open_dflash2(const char* path,const rc_config* cfg,const char* draft,rcptc_engine** out) {
    if(!draft) {if(out) *out=nullptr;return fail("sidecar path required");}
    return open_model(path,cfg,out,draft);
}
extern "C" int rc_direct_capacity(rcptc_engine* e,rc_capacity* out) {
    return guarded(e,[&]() -> int {
        if(!out) return fail("output required");
        auto p=e->peer.get();
        size_t local=e->weight_bytes,remote=p?p->worker->weights.used:0;
        if(e->quant) local+=e->quant->used;
        if(p && p->worker->quant) remote+=p->worker->quant->used;
        if(auto h=e->run->heads.get()) {
            local+=h->local.weight_bytes;
            remote+=h->remote->weight_bytes;
        }
        if(e->run->screen) local+=e->run->screen->weight_bytes;
        if(p && p->worker->screen) remote+=p->worker->screen->weight_bytes;
        if(e->run->proposal) local+=e->run->proposal->storage.used;
        if(e->run->flash) local+=df::Draft::bytes+e->run->flash->extra_weights;
        *out={local,remote,e->run->op.temp_weights?uint32_t(e->prefill_bytes):0u,
              p?uint64_t(p->calls):0,p?p->transferred():0,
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

template<class Result>
static int step_model(rcptc_engine* e,const rc_work* items,uint32_t n,Result* out,uint32_t cap) {
    return guarded(e,[&]() -> int {
        if(!items || !out || !n || e->cfg.mtp>=std::size(out->ids) || n>e->batch() || cap<n)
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
        // The primary stream already consumed the peer's event. Confirm the
        // secondary stream also completed successfully before publishing IDs.
        if(e->peer) {
            OnPeer device;
            e->peer->worker->stream.wait();
#ifdef RCPTC_TEST_LOST_PEER_ACK
            throw std::runtime_error("injected lost rank-1 completion");
#endif
        }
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
extern "C" int rc_direct_step(rcptc_engine* e,const rc_work* items,uint32_t n,rc_result* out,uint32_t cap) {
    return step_model(e,items,n,out,cap);
}
extern "C" int rc_direct_step8(rcptc_engine* e,const rc_work* items,uint32_t n,rc_result8* out,uint32_t cap) {
    return step_model(e,items,n,out,cap);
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

// No device addresses or unused tail bytes are serialized. The ten attention
// layers each store their ring, full pages and the two valid partial ranges.
extern "C" uint64_t rc_direct_state_bytes(uint32_t pos) {
    if(!pos || pos>RC_DIRECT_MAX_CONTEXT) return 0;
    return (30ull*scan_size+30*3*8192+9*8192)*sizeof(float)
        +10*(uint64_t(std::min(pos,8u))*128*sizeof(B)
              +pos*sizeof(KVPage::kv[0])+(pos/4)*sizeof(KVPage::index[0]));
}
namespace {
template<bool Load>
void transfer(Runner& r,int slot,int pos,U* bytes,size_t skip=0) {
    const auto& ids=r.slots.pages(slot);
    size_t offset=0;
    auto copy=[&](void* device,size_t n) {
        if(!n) return;
        if constexpr(Load)
            check(hipMemcpyAsync(device,bytes+offset,n,hipMemcpyHostToDevice,r.queue.s));
        else check(hipMemcpyAsync(bytes+offset,device,n,hipMemcpyDeviceToHost,r.queue.s));
        offset+=n;
    };
    auto local=r.gdn+slot*30*scan_size;
    if(!r.heads) {
        copy(local,30*scan_size*sizeof(float));
        for(int l=0;l<30;l++)
            copy(r.conv+(l*r.graphs.size()+slot)*conv_size,conv_size*sizeof(float));
    } else {
        // Preserve the unsharded snapshot ABI, including Q/K/V ordering
        // inside each of the three causal convolution frames.
        auto pair=[&](float* lo,float* hi,int count) {
            copy(lo,count*sizeof(float));
            OnPeer guard;
            if constexpr(Load)
                check(hipMemcpyAsync(hi,bytes+offset,count*sizeof(float),hipMemcpyHostToDevice,r.heads->math->s));
            else check(hipMemcpyAsync(bytes+offset,hi,count*sizeof(float),hipMemcpyDeviceToHost,r.heads->math->s));
            offset+=count*sizeof(float);
        };
        for(int l=0;l<30;l++)
            pair(local+l*scan_size,r.heads->state+(slot*30+l)*scan_size,scan_size/2);
        for(int l=0;l<30;l++) for(int t=0;t<3;t++) {
            auto lo=r.conv+(l*r.graphs.size()+slot)*conv_size+t*4096;
            auto hi=r.heads->conv+(slot*30+l)*conv_size+t*4096;
            pair(lo,hi,1024);
            pair(lo+1024,hi+1024,1024);
            pair(lo+2048,hi+2048,2048);
        }
        OnPeer guard;
        r.peer->worker->stream.wait();
    }
    copy(r.ple_history+slot*9*8192,9*8192*sizeof(float));
    const size_t full=pos/page_size;
    int tail=pos%page_size;
    for(KV& kv:r.kv) {
        copy(kv.tail+slot*8*128,std::min(pos,8)*128*sizeof(B));
        offset+=skip*sizeof(KVPage);
        for(size_t i=skip;i<full;) {
            auto j=i+1;
            while(j<full && ids[j]==ids[j-1]+1) ++j;
            copy(kv.pages+ids[i],(j-i)*sizeof(KVPage));
            i=j;
        }
        if(tail) {
            auto page=kv.pages+ids[full];
            copy(page->kv,tail*sizeof(KVPage::kv[0]));
            copy(page->index,tail/4*sizeof(KVPage::index[0]));
        }
    }
    r.queue.wait();
    if constexpr(Load) if(r.heads) {
        // Shared prefix pages already exist on both ranks.
        OnPeer guard;
        for(int l=0;l<10;l++) for(size_t i=skip;i<full+(tail!=0);i++) {
            auto page=ids[i];
            size_t n=i<full?sizeof(KVPage::kv):tail*sizeof(KVPage::kv[0]);
            check(hipMemcpyPeerAsync(r.heads->kv[l]+page,1,r.kv[l].pages+page,0,n,r.heads->math->s));
        }
        r.peer->worker->stream.wait();
    }
    require(offset==rc_direct_state_bytes(pos),"state layout mismatch");
}
}
extern "C" int rc_direct_export(rcptc_engine* e,uint64_t h,void* buffer,uint64_t len) {
    return guarded(e,[&]() -> int {
        auto q=e->get(h);
        if(!q || e->cfg.mtp || e->quant || !buffer || !len || len!=rc_direct_state_bytes(q->prompt.pos))
            return fail("invalid state export");
        transfer<false>(*e->run,q->prompt.id,q->prompt.pos,static_cast<U*>(buffer));
        return RC_OK;
    });
}
extern "C" int rc_direct_restore(rcptc_engine* e,const uint32_t* ids,uint32_t n,uint32_t limit,
                                 uint32_t pos,const void* buffer,uint64_t len,uint64_t sibling,uint64_t* out) {
    return guarded(e,[&]() -> int {
        if(!ids || !out || !limit || pos>=n || uint64_t(n)+limit-1>e->cfg.context ||
           e->cfg.mtp || e->quant || !buffer || !len || len!=rc_direct_state_bytes(pos))
            return fail("invalid state import");
        for(uint32_t i=0;i<n;i++) if(ids[i]>=vocab_size) return fail("invalid token ID");
        Request* parent=e->get(sibling);
        if(sibling && (!parent || uint32_t(parent->prompt.pos)<pos ||
                       !std::equal(ids,ids+pos,parent->prompt.tokens.begin())))
            return fail("stale or mismatched sibling");
        uint32_t shared=sibling?pos/page_size:0;
        rc_capacity cap{};
        if(rc_direct_capacity(e,&cap)!=RC_OK) return RC_FATAL;
        if(!cap.free_slots || (n+limit-2)/page_size+1>cap.free_pages+shared)
            return fail("capacity unavailable",RC_FULL);
        auto p=e->run->admit(std::vector<int>(ids,ids+n),int(limit),sibling&15,shared);
        p.pos=pos;
        transfer<true>(*e->run,p.id,p.pos,const_cast<U*>(static_cast<const U*>(buffer)),shared);
        int slot=p.id;
        *out=(++e->generation<<4)|slot;
        e->live[slot].emplace(Request{std::move(p),*out,int(limit)});
        return RC_OK;
    });
}
