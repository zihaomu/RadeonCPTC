// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "ops.hpp"
#include "peer.hpp"

namespace direct {
__global__ void stitch_heads(B* dst,const B* lo,const B* hi) {
    int i=blockIdx.x*256+threadIdx.x;
    int row=i/4096,c=i%4096;
    dst[i]=(c<2048?lo:hi)[row*2048+c%2048];
}

// Each rank projects its own Q,K,V,Z and gate rows. The halves own disjoint
// recurrent histories. Only the normalized outputs travel back to rank 0.
struct Heads {
    struct Rank {
        Arena memory;
        Layer layers[30];
        size_t weight_bytes=0;
        Rank(const Model& model,int rank,size_t extra):memory((size_t(768)<<20)+extra) {
            for(int i=0,n=0;i<40;i++) if(i%4!=3) {
                auto& layer=layers[n++];
                auto split=[&](const char* key,std::initializer_list<int> sizes,bool shared=false) {
                    auto w=model.layers[i].get(key);
                    auto dst=memory.take<B>(size_t(w.n)*w.k/(shared?1:2));
                    size_t base=0,at=0;
                    for(int width:sizes) {
                        int length=shared?width:width/2;
                        auto src=w.data+base+(shared?0:rank*length);
                        if(rank) check(hipMemcpyPeer(dst+at,1,src,0,length*sizeof(B)));
                        else check(hipMemcpy(dst+at,src,length*sizeof(B),hipMemcpyDeviceToDevice));
                        at+=length;
                        base+=width;
                    }
                    require(base==size_t(w.n)*w.k,"bad head split");
                    layer.w.emplace(key,Matrix{dst,shared?w.n:(w.n==1?1:w.n/2),w.n==1?int(at):w.k});
                };
                split("ssm_inz",{2048*2048,2048*2048,4096*2048,4096*2048});
                // Changing N from 64 to 32 changes the BF16 GEMM reduction
                // on gfx1201. Replicate the small gates and slice their output.
                split("ssm_ab",{64*2048},true);
                layer.gate_offset=rank*16;
                split("ssm_conv1d",{2048*4,2048*4,4096*4});
                split("ssm_a_log",{32});
                split("ssm_dt.bias",{32});
                split("ssm_norm",{128},true);
            }
            weight_bytes=memory.used;
        }
    };
    Peer& peer;
    int slots,pages;
    Rank local;
    std::unique_ptr<Rank> remote;
    std::unique_ptr<Math> math;
    float *state,*conv;
    Trial versions{};
    KVPage* kv[10];
    int* map;

    Heads(Peer& p,const Model& model,int count,int page_count,int depth):
        peer(p),slots(count),pages(page_count),local(model,0,0) {
        OnPeer guard;
        int trials=depth?depth+1:0;
        versions.replay=depth && enabled("RCPTC_GDN_REPLAY");
        bool compact=versions.replay && enabled("RCPTC_COMMIT_FUSE");
        size_t extra=size_t(count)*(65<<20)+size_t(trials)*((compact?2:versions.replay?5:65)<<20)+10*size_t(pages)*sizeof(KVPage)+(1<<20);
        remote=std::make_unique<Rank>(model,1,extra);
        auto& a=remote->memory;
        math=std::make_unique<Math>(p.worker->stream.s,p.worker->staging);
        state=a.take<float>(count*30*scan_size);
        conv=a.take<float>(count*30*conv_size);
        if(trials) {
            versions.gdn=a.take<float>(trials*30*(versions.replay?update_size:scan_size));
            if(compact) versions.appended=a.take<B>(trials*30*8192);
            else versions.conv=a.take<float>(trials*30*conv_size);
        }
        for(auto& k:kv) k=a.take<KVPage>(pages);
        map=a.take<int>(pages*slots);
    }
    ~Heads() {
        (void)hipSetDevice(1);
        (void)hipStreamSynchronize(math->s);
        math.reset();
        remote.reset();
        (void)hipSetDevice(0);
    }
    void admit(int slot,const std::vector<int>& ids) {
        OnPeer guard;
        check(hipMemsetAsync(state+slot*30*scan_size,0,30*scan_size*sizeof(float),math->s));
        check(hipMemsetAsync(conv+slot*30*conv_size,0,30*conv_size*sizeof(float),math->s));
        check(hipMemcpyAsync(map+slot*pages,ids.data(),ids.size()*sizeof(int),hipMemcpyHostToDevice,math->s));
        peer.worker->stream.wait();
    }
    void commit(int keep) {
        OnPeer guard;
        auto copy=[&](float* dst,const float* src,int width) {
            check(hipMemcpy2DAsync(dst,width*sizeof(float),src+(keep-1)*30*width,width*sizeof(float),
                                  width/2*sizeof(float),30,hipMemcpyDeviceToDevice,math->s));
        };
        if(versions.appended) commit_prefix(math->s,state,conv,nullptr,versions,keep,16);
        else {
            if(versions.replay) commit_updates(math->s,state,versions,keep,16);
            else copy(state,versions.gdn,scan_size);
            copy(conv,versions.conv,conv_size);
        }
        peer.worker->stream.wait();
    }
    void run(Math& op,const Layer& layer,int slot,int index,float* history,float* current,
             const B* x,B* y,int m,const Trial* trial) {
        Mark reset(op.scratch);
        auto lo=op.scratch.take<B>(m*2048);
        auto hi=op.scratch.take<B>(m*2048);
        auto joined=op.scratch.take<B>(m*4096);
        auto& worker=*peer.worker;
        size_t bytes=m*2048*sizeof(B);
        require(bytes<=peer.capacity,"GDN packet overflow");
        peer.issue(op.s,{x,worker.output,hi,bytes,bytes},[&](hipStream_t) {
            math->strict=op.strict;
            recurrent<16>(*math,remote->layers[index],nullptr,conv+(slot*30+index)*conv_size,
                          state+(slot*30+index)*scan_size,static_cast<B*>(worker.packet.ptr),
                          worker.output,m,trial?&versions:nullptr,index);
        });
        recurrent<16>(op,local.layers[index],nullptr,history+slot*conv_size,current,x,lo,m,trial,index);
        peer.join(op.s);
        stitch_heads<<<m*16,256,0,op.s>>>(joined,lo,hi);
        op.output_projection(joined,layer.get("ssm_out"),y,m);
    }
};
}
