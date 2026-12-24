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
                             int k,int bits,bool transform) {
    int t=threadIdx.x, i=blockIdx.x*128+t;
    float x;
    if(bits) {
        int row=i/k,col=i%k;
        unsigned state=0;
        for(int shift=0;shift<16;shift+=bits) {
            int r=(row&~255)|((row-shift/bits)&255);
            int bit=col*bits;
            const U* p=src+size_t(r)*k*bits/8+bit/8;
            unsigned word=p[0];
            if((bit&7)+bits>8) word|=unsigned(p[1])<<8;
            state|=((word>>(bit&7))&((1u<<bits)-1))<<shift;
        }
        x=float(table[state&65535])*scale[row]*group[col/128];
    } else {
        x=(lookup?lookup[src[i]]:float(reinterpret_cast<const I*>(src)[i]))*scale[i/width];
    }
    __shared__ float buf[128];
    if(transform) x=fwht<128>(x,buf);
    dst[i]=b(x);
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
            require(r.scheme=="trellis" && p.size()==5 && n%256==0,"invalid dense scheme");
            bits=p[0].bytes*8/size;
            require(bits>=3 && bits<=5 && p[0].bytes*8==size*bits,"invalid packed width");
            plane(p[1],1,n*4);plane(p[2],8,65536);plane(p[4],1,k/128*4);
            scales=tmp.upload<float>(p[1].data,n);
            table=tmp.upload<I>(p[2].data,65536);
            group=tmp.upload<float>(p[4].data,k/128);
        }
        auto src=tmp.upload<U>(p[0].data,p[0].bytes);
        expand_dense<<<size/128,128>>>(dst,src,scales,table,group,lut,width,k,bits,!r.transform.empty());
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
            auto id=std::to_string(e);
            auto name=prefix+(down?"ffn_down_exps.":"ffn_gate_up_exps.")+id+".weight";
            auto& r=file.get(name);
            require(r.shape==std::vector<uint64_t>{unsigned(n),unsigned(k)},"bad expert shape");
            if(down) require(layer.w.count("p"+id)==(r.scheme=="plain"),"mixed protection");
            if(r.scheme=="plain") {
                if(!down) layer.protected_ids.push_back(e);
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
            std::memcpy(codes.data()+e*stride,p[0].data,stride);
            auto s=scales.data()+e*(n+k/128);
            std::memcpy(s,p[1].data,n*4);
            std::memcpy(s+n,p[4].data,k/128*4);
        }
        require(down || table,"empty MAD bank");
        auto& bank=down?layer.down:layer.gu;
        if(peer) {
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
                for(int e=0;e<256;e++) {
                    std::memcpy(part.data()+e*stride/2,codes.data()+(2*e+rank)*stride/2,stride/2);
                    auto dst=gain.data()+e*(half+k/128);
                    auto src=scales.data()+e*(n+k/128);
                    std::copy_n(src+rank*half,half,dst);
                    std::copy_n(src+n,k/128,dst+half);
                }
                shard.cache=memory.take<I>(size_t(256)*half*k);
                shard.scales=memory.upload<float>(gain.data(),gain.size());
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
    void load(Model& model) {
        model.embed=dense("token_embd.weight",248320,2048);
        model.lm=dense("output.weight",248320,2048);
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
            experts(l,prefix,false);
            experts(l,prefix,true);
        }
    }
};
}
