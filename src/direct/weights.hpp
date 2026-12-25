// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "peer.hpp"
namespace direct {
inline float unpack(B x) {
    unsigned u=unsigned(x)<<16;
    float y;
    std::memcpy(&y,&u,sizeof(y));
    return y;
}
inline B pack_bf(float x) {
    unsigned u;
    std::memcpy(&u,&x,sizeof(u));
    return B((u+0x7fff+((u>>16)&1))>>16);
}
inline float fp8(int i) {
    int e=(i>>3)&15, m=i&7;
    float v=e?std::ldexp(1.f+m/8.f,e-7):std::ldexp(float(m),-9);
    return i&128?-v:v;
}

// Dense weights are unpacked once. The much larger routed banks stay packed.
__global__ void expand_dense(B* dst,const U* src,const float* scale,const I* table,
                             const float* group,const float* lookup,int width,
                             int k,int bits,bool transform,int span) {
    int t=threadIdx.x, i=blockIdx.x*128+t;
    float x;
    if(bits) {
        int row=i/k,col=i%k;
        unsigned state=0;
        for(int shift=0;shift<16;shift+=bits) {
            int r=(row&~(span-1))|((row-shift/bits)&(span-1));
            int bit=col*bits;
            const U* p=src+size_t(r)*k*bits/8+bit/8;
            unsigned word=p[0];
            if((bit&7)+bits>8) word|=unsigned(p[1])<<8;
            state|=((word>>(bit&7))&((1u<<bits)-1))<<shift;
        }
        x=float(table[state&65535]);
        x=group?x*scale[row]*group[col/128]:x*scale[i/128];
    } else {
        x=(lookup?lookup[src[i]]:float(reinterpret_cast<const I*>(src)[i]))*scale[i/width];
    }
    __shared__ float buf[128];
    if(transform) x=fwht<128>(x,buf);
    dst[i]=b(x);
}

__global__ void draft_bank(B* out,const U* code,const U* gain,const float* lookup,
                            float outer,const float* book) {
    int i=blockIdx.x*128+threadIdx.x;
    float scale=roundb(lookup[gain[i/64]]*outer);
    float value=book[(code[i/2]>>(4*(i&1)))&15]*scale;
    __shared__ float tmp[128];
    out[i]=b(fwht<128>(value,tmp));
}

// W8A8 targets small decode/verification batches. Only the explicit
// HC prefill experiment can also consume its packed Down weights.
inline std::unique_ptr<Arena> quantize_dense(std::vector<Matrix*> matrices) {
    if(matrices.empty()) return {};
    size_t bytes=sizeof(QuantInput)+256;
    for(auto w:matrices) {
        require(w->k<=8192 && w->k%128==0,"unsupported W8A8 dimension");
        bytes+=size_t(w->n)*(w->k+sizeof(float))+512;
    }
    auto pool=std::make_unique<Arena>(bytes);
    auto a=pool->take<QuantInput>(1);
    for(auto w:matrices) {
        w->workspace=a;
        w->packed=pool->take<I>(size_t(w->n)*w->k);
        w->scale=pool->take<float>(w->n);
        quantize_rows<<<w->n,256>>>(w->data,w->packed,w->scale,w->k);
        check(hipGetLastError());
    }
    check(hipStreamSynchronize(nullptr));
    return pool;
}
inline std::unique_ptr<Arena> prepare_dense(Model& model,Peer* peer) {
    std::vector<Matrix*> list;
    auto v=option("RCPTC_INT8");
    if(v.empty()) return {};
    bool gdn=false,hc=false,lm=false;
    for(size_t begin=0;;) {
        auto end=v.find(',',begin);
        auto key=v.substr(begin,end-begin);
        if(key=="gdn") gdn=true;
        else if(key=="hc") hc=true;
        else if(key=="lm") lm=true;
        else require(false,"RCPTC_INT8 expects gdn,hc,lm");
        if(end==std::string::npos) break;
        begin=end+1;
    }
    for(int i=0;i<=40;i++) {
        auto& layer=i==40?model.final:model.layers[i];
        for(auto& [key,w]:layer.w) {
            if((gdn && (key=="ssm_inz" || key=="ssm_out")) ||
               (hc && (key.find("hc_up")!=std::string::npos || key.find("hc_down")!=std::string::npos)))
                list.push_back(&w);
        }
    }
    if(lm) {
        list.push_back(&model.lm);
        if(peer) {
            OnPeer device;
            peer->worker->quant=quantize_dense({&peer->worker->lm});
        }
    }
    return quantize_dense(list);
}

struct Loader {
    const rcptc::Rad& file;
    Arena& pool;
    Arena tmp{size_t(600)<<20};
    float* lookup;
    I* cptc;
    Peer* peer;
    explicit Loader(const rcptc::Rad& rad,Arena& weights,Peer* other=nullptr):file(rad),pool(weights),peer(other) {
        float values[256];
        for(int i=0;i<256;++i) values[i]=fp8(i);
        lookup=pool.upload<float>(values,256);
        std::vector<I> codes(65536);
        for(int i=0;i<65536;++i) codes[i]=rcptc::level(i);
        cptc=pool.upload<I>(codes.data(),codes.size());
    }
    static void plane(const rcptc::Plane& p,int type,size_t bytes) {
        require(p.type==unsigned(type) && p.bytes==bytes,"unexpected RAD plane");
    }
    Matrix dense(const std::string& name,int n,int k) {
        const auto& r=file.get(name);
        auto& p=r.planes;
        size_t size=size_t(n)*k;
        bool flat=r.shape==std::vector<uint64_t>{size};
        bool mat=r.shape==std::vector<uint64_t>{unsigned(n),unsigned(k)};
        bool conv=k==4 && r.shape==std::vector<uint64_t>{8192,1,4};
        require(mat || (n==1 && flat) || (conv && n==8192),"invalid dense shape");
        if(r.scheme=="plain") {
            plane(p.at(0),3,2*size);
            return {pool.upload<B>(p[0].data,size),n,k};
        }
        Mark reset(tmp);
        auto dst=pool.take<B>(size);
        const float *scales=nullptr,*group=nullptr,*lut=nullptr;
        const I* table=nullptr;
        int bits=0,width=0;
        require(r.transform.empty() || r.transform=="fwht128","unexpected basis");
        require(k%128==0,"bad projection width");
        if(r.scheme=="affine") {
            require(p.size()==2 && (p[0].type==4 || p[0].type==8) && p[0].bytes==size,"bad affine");
            if(p[0].type==4) lut=lookup;
            int bytes=p[1].type==1?4:2;
            size_t ns=p[1].bytes/bytes;
            require(ns && size%ns==0 && ns<=size && ns%n==0,"invalid group scaling");
            width=size/ns;
            if(bytes==4) {
                plane(p[1],1,ns*4);
                scales=tmp.upload<float>(p[1].data,ns);
            } else {
                plane(p[1],3,ns*2);
                std::vector<float> v(ns);
                for(size_t i=0;i<ns;++i) v[i]=unpack(reinterpret_cast<const B*>(p[1].data)[i]);
                scales=tmp.upload<float>(v.data(),ns);
            }
        } else {
            require(r.scheme=="trellis" && (p.size()==5 || p.size()==4) && n%256==0,"invalid dense scheme");
            bits=p[0].bytes*8/size;
            require(bits>=3 && bits<=5 && p[0].bytes*8==size*bits,"invalid packed width");
            plane(p[2],8,65536);
            table=tmp.upload<I>(p[2].data,65536);
            if(p.size()==5) {
                plane(p[1],1,n*4);plane(p[4],1,k/128*4);
                scales=tmp.upload<float>(p[1].data,n);
                group=tmp.upload<float>(p[4].data,k/128);
            } else {
                plane(p[1],3,size/128*2);
                std::vector<float> gain(size/128);
                for(size_t i=0;i<gain.size();i++) gain[i]=unpack(reinterpret_cast<const B*>(p[1].data)[i]);
                scales=tmp.upload<float>(gain.data(),gain.size());
            }
        }
        auto src=tmp.upload<U>(p[0].data,p[0].bytes);
        expand_dense<<<size/128,128>>>(dst,src,scales,table,group,lut,width,k,bits,!r.transform.empty(),
            name=="blk.40.ffn_gate_up_shexp.weight"?128:256);
        check(hipGetLastError());
        check(hipStreamSynchronize(nullptr));
        return {dst,n,k};
    }
    void experts(Layer& layer,const std::string& prefix,bool down) {
        int n=down?2048:1024,k=down?512:2048;
        size_t stride=size_t(n)*k/2;
        std::vector<U> codes(256*stride);
        std::vector<float> scales(256*(n+k/128));
        const U* table=nullptr;
        for(int e=0;e<256;e++) {
            int index=layer.striped_experts?stripe_expert(e):e;
            auto id=std::to_string(index);
            auto name=prefix+(down?"ffn_down_exps.":"ffn_gate_up_exps.")+std::to_string(e)+".weight";
            auto& r=file.get(name);
            require(r.shape==std::vector<uint64_t>{unsigned(n),unsigned(k)},"bad expert shape");
            if(down) require(layer.w.count("p"+id)==(r.scheme=="plain"),"mixed protection");
            if(r.scheme=="plain") {
                if(!down) layer.protected_ids.push_back(index);
                layer.w.emplace((down?"d":"p")+id,dense(name,n,k));
                continue;
            }
            auto& p=r.planes;
            require(r.scheme==(down?"cptc16q5":"trellis") && r.transform=="fwht128"
                    && p.size()==5 && p[0].bytes==stride,"expected CPTC4 Down and MAD Gate/Up");
            plane(p[1],1,n*4);plane(p[4],1,k/128*4);
            if(!down) {
                plane(p[2],8,65536);
                if(!table) table=p[2].data;
                else require(!std::memcmp(table,p[2].data,65536),"inconsistent MAD table");
            }
            std::memcpy(codes.data()+index*stride,p[0].data,stride);
            auto s=scales.data()+index*(n+k/128);
            std::memcpy(s,p[1].data,n*4);
            std::memcpy(s+n,p[4].data,k/128*4);
        }
        require(down || table,"empty MAD bank");
        auto& bank=down?layer.down:layer.gu;
        if(peer && !layer.local_experts) {
            // Both split boundaries are multiples of the 128-row trellis
            // period. Build the same signed weight bytes on the two devices.
            int half=n/2;
            std::vector<U> part(128*stride);
            std::vector<float> gain(256*(half+k/128));
            std::vector<I> lut(65536);
            if(down) for(int i=0;i<65536;i++) lut[i]=rcptc::level(i);
            else std::memcpy(lut.data(),table,lut.size());
            auto upload=[&](int rank,Expert& shard,Arena& memory,Arena& temp) {
                Mark reset(temp);
                if(peer->owned) {
                    // Contiguous expert ownership. Keep both complete matrices
                    // on the same device and preserve every LUT byte and scale.
                    size_t count=128*(n+k/128);
                    shard.scales=memory.upload<float>(scales.data()+rank*count,count);
                    shard.cache=memory.take<I>(size_t(128)*n*k);
                    auto words=temp.upload<unsigned>(reinterpret_cast<const unsigned*>(
                        codes.data()+rank*128*stride),128*stride/4);
                    auto book=temp.upload<I>(lut.data(),lut.size());
                    materialize<<<dim3(n*k/8/256,128),256>>>(words,book,shard.cache,k);
                    check(hipGetLastError());
                    check(hipStreamSynchronize(nullptr));
                    return;
                }
                for(int e=0;e<256;e++) {
                    std::memcpy(part.data()+e*stride/2,codes.data()+(2*e+rank)*stride/2,stride/2);
                    auto dst=gain.data()+e*(half+k/128);
                    auto src=scales.data()+e*(n+k/128);
                    std::copy_n(src+rank*half,half,dst);
                    std::copy_n(src+n,k/128,dst+half);
                }
                shard.scales=memory.upload<float>(gain.data(),gain.size());
                if(down && peer->packed_down) {
                    shard.codes=memory.upload<unsigned>(part.data(),part.size()/4);
                    shard.book=memory.upload<I>(lut.data(),lut.size());
                    return;
                }
                shard.cache=memory.take<I>(size_t(256)*half*k);
                auto words=temp.upload<unsigned>(part.data(),part.size()/4);
                auto book=temp.upload<I>(lut.data(),lut.size());
                materialize<<<half*k/8,256>>>(words,book,shard.cache,k);
                check(hipGetLastError());
                check(hipStreamSynchronize(nullptr));
            };
            upload(0,bank,pool,tmp);
            OnPeer device;
            upload(1,down?layer.down_peer:layer.gu_peer,peer->worker->weights,peer->worker->staging);
            return;
        }
        bank={pool.upload<unsigned>(codes.data(),codes.size()/4),
              pool.upload<float>(scales.data(),scales.size()),down?cptc:pool.upload<I>(table,65536)};
    }
    void load_predictor(Model& model) {
        auto& l=model.draft;
        auto add=[&](const std::string& key,int n,int k,bool head=false) {
            l.w.emplace(key,dense((head?"mtp.":"blk.40.")+key+".weight",n,k));
        };
        for(std::string p:{"attn_","ffn_","output_"}) {
            add(p+"hc_norm",1,8192,true);
            add(p+"hc_down",256,8192,true);
            add(p+"hc_up",8192,256,true);
            if(p!="output_") add(p+"hc_inject",4,8192,true);
        }
        add("pre_fc_norm_hidden",1,8192,true);
        add("pre_fc_norm_embedding",1,2048,true);
        add("fc_embedding",2048,2048,true);
        add("fc_hidden",2048,2048,true);
        add("attn_qg",8192,2048);add("attn_k",512,2048);add("attn_v",512,2048);
        add("attn_q_norm",1,256);add("attn_k_norm",1,256);
        add("attn_output",2048,4096);add("qsa_qk",640,2048);
        add("qsa_k_norm",1,128);add("qsa_q_norm",1,128);
        add("ffn_gate_inp",256,2048);add("ffn_gate_shexp",1,2048);
        add("ffn_gate_up_shexp",1024,2048);add("ffn_down_shexp",2048,512);
        // The auxiliary layer uses affine FP4 with an FP8 group gain,
        // independent of the trunk's two trellis codecs.
        for(bool down:{false,true}) {
            int n=down?2048:1024,k=down?512:2048;
            size_t count=n*k;
            B*& data=down?l.draft_down:l.draft_gu;
            data=pool.take<B>(256*count);
            for(int e=0;e<256;e++) {
                Mark reset(tmp);
                auto prefix=down?"blk.40.ffn_down_exps.":"blk.40.ffn_gate_up_exps.";
                const auto& r=file.get(prefix+std::to_string(e)+".weight");
                const auto& p=r.planes;
                require(r.shape==std::vector<uint64_t>{unsigned(n),unsigned(k)} &&
                        r.scheme=="affine" && r.transform=="fwht128" && p.size()==4,
                        "unexpected draft bank");
                plane(p[0],19,count/2);plane(p[1],4,count/64);
                plane(p[2],1,4);plane(p[3],1,64);
                auto codes=tmp.upload<U>(p[0].data,count/2);
                auto gain=tmp.upload<U>(p[1].data,count/64);
                auto book=tmp.upload<float>(p[3].data,16);
                float outer;
                std::memcpy(&outer,p[2].data,sizeof(float));
                draft_bank<<<count/128,128>>>(data+e*count,codes,gain,lookup,outer,book);
                check(hipGetLastError());
                check(hipStreamSynchronize(nullptr));
            }
        }
    }
    void load(Model& model) {
        model.embed=dense("token_embd.weight",248320,2048);
        model.lm=dense("output.weight",248320,2048);
        if(peer) {
            model.lm.n/=2;
            if(peer->striped) swap_strips(model.lm.data,model.lm.n);
            size_t n=size_t(model.lm.n)*model.lm.k;
            auto& worker=*peer->worker;
            OnPeer device;
            worker.lm={worker.weights.take<B>(n),model.lm.n,model.lm.k};
            check(hipMemcpyPeerAsync(worker.lm.data,1,model.lm.data+n,0,n*sizeof(B),worker.stream.s));
            worker.stream.wait();
            pool.used-=n*sizeof(B);
        }
        auto& ple=file.get("blk.1.ple_ngram.weight");
        require(ple.scheme=="affine" && ple.planes.size()==2,"missing PLE");
        plane(ple.planes[0],4,160003584ull*128);plane(ple.planes[1],3,2);
        model.table=ple.planes[0].data;
        float gain=unpack(*reinterpret_cast<const B*>(ple.planes[1].data));
        for(int i=0;i<256;i++) model.decode[i]=pack_bf(fp8(i)*gain);
        auto field=[&](std::string name,int64_t* dst,int count) {
            auto& p=file.get("blk.1.ple_"+name).planes.at(0);
            plane(p,12,8*count);
            std::memcpy(dst,p.data,8*count);
        };
        field("mult",model.mult,3);field("vocab_sizes",model.vocab,16);field("offsets",model.offset,16);
        for(int j=0;j<16;j++) require(model.vocab[j]>0 && model.vocab[j]<=160003584 &&
            model.offset[j]>=0 && model.offset[j]<=160003584-model.vocab[j],"bad PLE range");
        for(int i=0;i<=40;i++) {
            auto& l=i==40?model.final:model.layers[i];
            std::string prefix=i==40?"":"blk."+std::to_string(i)+".";
            auto add=[&](std::string name,int n,int k,bool suffix=true) {
                l.w.emplace(name,dense(prefix+name+(suffix?".weight":""),n,k));
            };
            auto hc=[&](std::string p) {
                add(p+"hc_norm",1,8192);add(p+"hc_down",256,8192);
                add(p+"hc_up",8192,256);
                if(i<40) add(p+"hc_inject",4,8192);
            };
            if(i==40) {hc("output_");break;}
            hc("attn_");hc("ffn_");
            add("ffn_gate_inp",256,2048);add("ffn_gate_shexp",1,2048);
            add("ffn_gate_up_shexp",1024,2048);add("ffn_down_shexp",2048,512);
            if(i%4==3) {
                add("attn_qg",8192,2048);add("attn_k",512,2048);add("attn_v",512,2048);
                add("attn_q_norm",1,256);add("attn_k_norm",1,256);
                add("attn_output",2048,4096);add("qsa_qk",640,2048);
                add("qsa_k_norm",1,128);add("qsa_q_norm",1,128);
            } else {
                add("ssm_inz",12288,2048);add("ssm_ab",64,2048);
                add("ssm_a_log",1,32,false);add("ssm_dt.bias",1,32,false);
                add("ssm_conv1d",8192,4);add("ssm_norm",1,128);add("ssm_out",2048,4096);
            }
            if(i==1) {
                add("ple_key",8192,2048);add("ple_value",2048,2048);add("ple_conv",8192,4);
                for(auto z:{"ple_norm_key","ple_norm_query","ple_norm_conv"}) add(z,1,8192);
            }
            // Keep the last one or two layers of each group of eight on
            // rank 0 as packed banks. No duplicate weights on rank 1.
            l.local_experts=peer && (i%8>=8-peer->local_span);
            l.striped_experts=peer && !l.local_experts && peer->layout[i]=='1';
            experts(l,prefix,false);
            experts(l,prefix,true);
        }
    }
};
}
