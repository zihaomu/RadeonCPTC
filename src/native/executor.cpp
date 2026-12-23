// SPDX-License-Identifier: Apache-2.0
// Independent Qwen4 TP1 and TP2 executor. The caller prepares a trusted tensor bank once.
// All decode steps, including sparse selection and sampling, run in C++.
#include "generate.hpp"
#include <torch/library.h>
#include <torch/custom_class.h>
#include <ATen/hip/HIPGraph.h>
#include <c10/core/StreamGuard.h>
#include <chrono>
#include <mutex>
#include <c10/hip/HIPStream.h>
#include <c10/core/DeviceGuard.h>
#include "radeoncptc/hip.h"
#include <array>
#include <unordered_map>

extern "C" int rcptc_expert4(const int*,const unsigned*,const float*,const int8_t*,
                             const int8_t*,const float*,uint16_t*,int,int,int,void*);

namespace {
using T = at::Tensor;
using Bank = c10::Dict<std::string,T>;
using Map = std::unordered_map<std::string,T>;
using namespace at::indexing;
constexpr auto bf=at::kBFloat16;
constexpr auto fp=at::kFloat;

T proj(const T& x,const T& w) {
    if(x.size(0)<16)
        return at::linear(at::constant_pad_nd(x,{0,0,0,16-x.size(0)},0),w).narrow(0,0,x.size(0));
    return at::linear(x,w);
}
T rms(const T& x,const T& w) {
    T z=x.to(fp);
    return z*at::rsqrt(z.square().mean(-1,true)+1.e-6)*(1+w.to(fp));
}
T rotate(const T& x,const T& pos) {
    T th=at::pow(10000000.,-at::arange(32,x.options().dtype(at::kLong))/32);
    T a=pos.view({-1,1,1})*th;
    T c=a.cos(), s=a.sin(), l=x.slice(-1,0,32), r=x.slice(-1,32,64);
    return at::cat({l*c-r*s,r*c+l*s,x.slice(-1,64)},-1);
}
T fwht(T x) {
    auto sizes=x.sizes().vec();
    x=x.to(fp);
    for(int n=1;n<256;n*=2) {
        auto v=x.reshape({-1,2,n}).unbind(1);
        x=at::stack({v[0]+v[1],v[0]-v[1]},1);
    }
    return x.reshape(sizes)/16;
}
void* current() { return c10::hip::getCurrentHIPStream().stream(); }
T signed_transform(const T& x,const T& sign,bool fused,bool post=false) {
    if(!fused) {
        if(!post) return fwht(x*sign);
        return (fwht(x).view({-1,16,256})*sign).view(x.sizes());
    }
    T data=x.to(fp).contiguous(), y=at::empty_like(data);
    TORCH_CHECK(data.numel()%256==0 && sign.numel()==256 && sign.is_contiguous());
    TORCH_CHECK(!rcptc_rotate256(data.data_ptr<float>(),sign.data_ptr<float>(),
            y.data_ptr<float>(),data.numel()/256,post,current()),"rotation");
    return y;
}
T pack(const T& kv,const T& sign,bool fused) {
    T z=signed_transform(kv.transpose(1,2),sign,fused), peak=z.abs().amax(-1,true);
    T best=at::full_like(peak,INFINITY), chosen=at::zeros_like(peak);
    auto codes=[&](const T& scale) {
        return (z*at::where(scale>0,scale.reciprocal(),0.)).floor().clamp(-8,7);
    };
    for(int j=0;j<16;j++) {
        T scale=(peak*((32-j)/240.)).clamp_max(8192).to(at::kHalf).to(fp);
        T err=((codes(scale)+0.5)*scale-z).square().sum(-1,true);
        chosen=at::where(err<best,scale,chosen);
        best=at::minimum(err,best);
    }
    T q=at::bitwise_and(codes(chosen).to(at::kChar).to(at::kByte),15);
    T bits=(q.slice(-1,0,256,2)+q.slice(-1,1,256,2)*16).flatten(-2);
    return at::cat({bits,chosen.to(at::kHalf).contiguous().view(at::kByte).flatten(-2)},-1);
}
// ATen establishes dependencies between the two current HIP streams.
// Never reduce rounded projection partials: concatenate disjoint channels.
T transfer(const T& x,c10::Device to) {
    return x.device()==to?x:x.to(to,x.scalar_type(),true);
}
// Count the payload and number of peer submissions in the model, excluding
// external snapshot import/export. Submission counts are not GPU timings.
struct Transfers {
    int64_t calls=0,bytes=0;
    T send(const T& x,c10::Device to) {
        TORCH_CHECK(x.device()!=to);
        ++calls;
        bytes+=x.nbytes();
        return transfer(x,to);
    }
    template<size_t N>
    std::array<T,N> pack(const std::array<T,N>& tensors,c10::Device to) {
        std::vector<T> bytes;
        int64_t offset=0;
        for(auto& x:tensors) {
            TORCH_CHECK(offset%x.element_size()==0,"misaligned peer payload");
            bytes.push_back(x.contiguous().view({-1}).view(at::kByte));
            offset+=x.nbytes();
        }
        auto data=send(at::cat(bytes),to);
        c10::DeviceGuard guard(to);
        std::array<T,N> result;
        offset=0;
        for(size_t i=0;i<N;++i) {
            const T& x=tensors[i];
            result[i]=data.narrow(0,offset,x.nbytes()).view(x.scalar_type()).view(x.sizes());
            offset+=x.nbytes();
        }
        return result;
    }
};

// A fixed-shape island owns its inputs and graph outputs. Replay results
// must be copied before a caller can retain them in a new session state.
struct DecodeGraph {
    std::vector<T> input,output;
    std::unique_ptr<at::cuda::CUDAGraph> graph;
    int64_t replays=0,capture_us=0;
    bool warm=false;

    template<class F>
    std::vector<T> run(const std::vector<T>& args,F fn) {
        if(!warm) {
            auto y=fn(args);
            warm=true;
            return y;
        }
        if(!graph) {
            input.clear();
            for(auto& x:args) input.push_back(x.contiguous().clone());
            auto capture=std::make_unique<at::cuda::CUDAGraph>();
            auto begin=std::chrono::steady_clock::now();
            capture->capture_begin();
            try {
                output=fn(input);
            } catch(...) {
                try {capture->capture_end();} catch(...) {}
                throw;
            }
            capture->capture_end();
            capture_us+=std::chrono::duration_cast<std::chrono::microseconds>(
                std::chrono::steady_clock::now()-begin).count();
            graph=std::move(capture);
        }
        TORCH_CHECK(input.size()==args.size());
        for(size_t i=0;i<args.size();++i) {
            TORCH_CHECK(input[i].sizes()==args[i].sizes() &&
                        input[i].scalar_type()==args[i].scalar_type() &&
                        input[i].device()==args[i].device(),"incompatible decode graph input");
            input[i].copy_(args[i]);
        }
        graph->replay();
        ++replays;
        std::vector<T> values;
        for(auto& t:output) values.push_back(t.clone());
        return values;
    }
};

struct Layer {
    Map w,peer,state;
    bool dual() const {return !peer.empty();}
    c10::Device remote() const {return peer.at("gu0").device();}
    Transfers scan_io,attn_io,moe_io;
    int64_t remote_attention=0,remote_scan=0,remote_experts=0;
    struct Cursor {
        Map& active;
        Map& saved;
        Cursor(Map& active,Map& saved):active(active),saved(saved) {active.swap(saved);}
        ~Cursor() {active.swap(saved);}
    };
    bool ordered=false,fused=false,graphs=false;
    DecodeGraph moe_graph,attention_graph;
    bool attention_graphs=false,coalesce=false,bf16_index=false;
    int64_t direct=0,paired_tiles=0;
    std::vector<int> protected_ids;
    T weight(const std::string& name) const {return w.at(name);}
    std::pair<T,T> hc(const T& h,const std::string& p) {
        if(h.size(0)>1 && h.size(0)<=4) {
            std::vector<T> xs, gs;
            for(auto& row:h.split(1)) {
                auto [x,g]=hc(row,p);
                xs.push_back(x);
                if(g.defined()) gs.push_back(g);
            }
            return {at::cat(xs),gs.empty()?T():at::cat(gs)};
        }
        T z=rms(h,weight(p+"hc_norm").view({4,2048}));
        T f=z.flatten(1).to(bf);
        T mix=proj(at::silu(proj(f,weight(p+"hc_down"))/4),weight(p+"hc_up"));
        T x=(mix.view_as(z).to(fp).sigmoid()*z).mean(1).to(bf);
        T gate;
        if(p!="output_") gate=(2*(proj(f,weight(p+"hc_inject")).to(fp)/4).sigmoid()).unsqueeze(2);
        return {x,gate};
    }
    T conv(const T& x,const T& weights,const std::string& key,int stride) {
        T history=state.count(key)?state.at(key):x.new_zeros({3*stride,x.size(1)});
        T data=at::cat({history,x});
        state[key]=data.slice(0,-3*stride).clone();
        if(fused) {
            T input=data.to(fp).contiguous(),kernel=weights.to(fp).contiguous();
            T result=at::empty({x.size(0),8192},input.options());
            TORCH_CHECK(kernel.numel()==8192*4 && x.size(1)==8192 &&
                        input.size(0)==x.size(0)+3*stride);
            TORCH_CHECK(!rcptc_causal4(input.data_ptr<float>(),kernel.data_ptr<float>(),
                        result.data_ptr<float>(),x.size(0),stride,current()),"causal4");
            return result;
        }
        T result;
        for(int i=0;i<4;i++) {
            T term=data.narrow(0,i*stride,x.size(0)).to(fp)*weights.select(1,0).select(1,i);
            result=i?result+term:term;
        }
        return at::silu(result);
    }
    T ple(const T& h,const T& ids,const Map& global) {
        if(ids.size(0)>1 && ids.size(0)<=4) {
            std::vector<T> rows;
            for(int i=0;i<ids.size(0);i++)
                rows.push_back(ple(h.narrow(0,i,1),ids.narrow(0,i,1),global));
            return at::cat(rows);
        }
        T history=state.count("tokens")?state.at("tokens"):at::full({2},248044,ids.options());
        T seq=at::cat({history,ids});
        state["tokens"]=seq.slice(0,-2).clone();
        T mask=at::zeros_like(ids,ids.options().dtype(at::kBool)), mixed=at::zeros_like(ids);
        std::vector<T> address;
        for(int j=0;j<3;j++) {
            T v=at::where(mask,248044,seq.narrow(0,2-j,ids.size(0)));
            mask=at::logical_or(mask,v==248044);
            mixed=at::bitwise_xor(mixed,v*global.at("mult")[j]);
            if(j) address.push_back(at::remainder(mixed.unsqueeze(1),global.at("vocab").narrow(0,(j-1)*8,8))
                              +global.at("offset").narrow(0,(j-1)*8,8));
        }
        T rows=global.at("table").index({at::cat(address,1)});
        T z=(rows.view(at::kFloat8_e4m3fn).to(fp)*global.at("ple_scale")).reshape({-1,2048}).to(bf).to(h.device());
        T k=rms(proj(z,weight("ple_key")).view_as(h),weight("ple_norm_key").view({4,-1}));
        T q=rms(h,weight("ple_norm_query").view({4,-1}));
        T score=(k*q).sum(2,true)*(1./std::sqrt(2048.));
        T value=(score.sign()*score.abs().clamp_min(1.e-6).sqrt()).sigmoid()*proj(z,weight("ple_value")).unsqueeze(1);
        T gvn=rms(value,weight("ple_norm_conv").view({4,-1})).flatten(1);
        return (h+value+conv(gvn,weight("ple_conv"),"ple",3).view_as(h)).to(bf);
    }
    std::vector<T> project_delta(const T& x) {
        auto n=x.size(0);
        T z=proj(x,weight("ssm_inz"));
        auto ab=proj(x,weight("ssm_ab")).to(fp).chunk(2,-1);
        auto parts=conv(z.slice(1,0,8192),weight("ssm_conv1d"),"conv",1).split_with_sizes({2048,2048,4096},-1);
        auto unit=[&](T t) {
            t=t.reshape({n,16,128});
            return (t*at::rsqrt(t.square().sum(2,true)+1.e-6)).flatten(1);
        };
        T qk=at::cat({unit(parts[0])*(1./std::sqrt(128.)),unit(parts[1])},1);
        T v=parts[2].contiguous(), beta=ab[1].sigmoid();
        T d=(-weight("ssm_a_log").to(fp).exp()*at::softplus(ab[0]+weight("ssm_dt.bias"))).exp();
        return {z,qk,v,d,beta,state.at("conv")};
    }
    T delta(const T& x) {
        auto n=x.size(0);
        std::vector<T> parts;
        if(attention_graphs && dual() && n==1 && state.count("conv")) {
            // Keep communication and the two rank-local scans out of capture.
            // The projection reads only rank 0's current convolution history.
            parts=attention_graph.run({x,state.at("conv")},[&](const std::vector<T>& in) {
                Map work{{"conv",in[1]}};
                Cursor private_state(state,work);
                return project_delta(in[0]);
            });
            state["conv"]=parts[5];
        } else parts=project_delta(x);
        T z=parts[0],qk=parts[1],v=parts[2],d=parts[3],beta=parts[4];
        auto scan=[&](const T& q,const T& value,const T& decay,const T& b,int rank) {
            c10::DeviceGuard guard(q.device());
            const int heads=dual()?16:32;
            std::string key=rank?"gdn_peer":"gdn";
            T cur=state.count(key)?state.at(key).clone():q.new_zeros({heads,128,128});
            T out=q.new_empty({n,heads*128});
            TORCH_CHECK(value.numel()==n*heads*128 && q.numel()==value.numel() &&
                        decay.numel()==n*heads && b.numel()==n*heads &&
                        cur.numel()==heads*128*128 && cur.device()==q.device() &&
                        q.is_contiguous() && decay.is_contiguous() && b.is_contiguous() &&
                        value.is_contiguous() && cur.is_contiguous());
            auto fn=dual()?rcptc_gdn_half:rcptc_gdn;
            TORCH_CHECK(!fn(q.data_ptr<float>(),value.data_ptr<float>(),decay.data_ptr<float>(),
                b.data_ptr<float>(),cur.data_ptr<float>(),out.data_ptr<float>(),n,current()),"GDN");
            state[key]=cur;
            return out;
        };
        T o;
        if(dual()) {
            // Each rank owns eight Q/K heads and their sixteen V states.
            auto local=[&](int rank) {
                T q=qk.view({n,2,2048}).narrow(2,rank*1024,1024).contiguous().view({n,2048});
                auto half=[&](const T& t) {return t.chunk(2,1)[rank].contiguous();};
                if(!rank) return scan(q,half(v),half(d),half(beta),0);
                if(coalesce && n==1) {
                    auto packet=scan_io.pack<4>({q,half(v),half(d),half(beta)},remote());
                    return scan(packet[0],packet[1],packet[2],packet[3],1);
                }
                q=scan_io.send(q,remote());
                auto part=[&](const T& t) {return scan_io.send(half(t),remote());};
                return scan(q,part(v),part(d),part(beta),1);
            };
            T second=local(1),first=local(0);
            o=at::cat({first,scan_io.send(second,x.device())},1);
            ++remote_scan;
        } else o=scan(qk,v,d,beta,0);
        o=o.view({-1,32,128});
        o=o*at::rsqrt(o.square().mean(-1,true)+1.e-6)*weight("ssm_norm");
        return proj((o.flatten(1)*z.slice(1,8192).to(fp).sigmoid()).to(bf),weight("ssm_out"));
    }
    T recurrent_step(const T& x) {
        // Input history belongs to one specific request, even in a mixed
        // batch. The scan clones it before writing the next state.
        if(!attention_graphs || dual() || x.size(0)!=1 ||
           !state.count("conv") || !state.count("gdn")) return delta(x);
        auto outputs=attention_graph.run({x,state.at("conv"),state.at("gdn")},
            [&](const std::vector<T>& in) {
                Map work{{"conv",in[1]},{"gdn",in[2]}};
                Cursor private_state(state,work);
                auto y=delta(in[0]);
                return std::vector<T>{y,state.at("conv"),state.at("gdn")};
            });
        state["conv"]=outputs[1];
        state["gdn"]=outputs[2];
        return outputs[0];
    }
    // Round index operands at the model boundaries, retaining the fixed
    // FP32 reduction and the existing i4r attention cache representation.
    T index_operand(const T& x) const {
        return bf16_index?x.to(bf).to(fp):x;
    }
    std::vector<T> project_qsa(const T& x,const T& p,const T& sign) {
        int m=x.size(0);
        auto qg=proj(x,weight("attn_qg")).view({m,16,512}).chunk(2,-1);
        T q=signed_transform(rotate(rms(qg[0],weight("attn_q_norm")),p),sign,fused);
        T k=rotate(rms(proj(x,weight("attn_k")).view({m,2,256}),weight("attn_k_norm")),p);
        T v=proj(x,weight("attn_v")).view({m,2,256});
        T kv=pack(at::stack({k,v},1).to(bf),sign,fused);
        T qk=proj(x,weight("qsa_qk")).view({m,5,128});
        T query=index_operand(rotate(index_operand(rms(qk.slice(1,0,4),weight("qsa_q_norm"))),p));
        return {q,kv,query,qk.select(1,4),qg[1]};
    }
    T qsa(const T& x,int pos,const T& sign,void* stream) {
        int m=x.size(0);
        if(m>1 && m<=4) {
            std::vector<T> results;
            for(int j=0;j<m;j++) results.push_back(qsa(x.narrow(0,j,1),pos+j,sign,stream));
            return at::cat(results);
        }
        auto idx=x.options().dtype(at::kLong);
        T p=at::arange(pos,pos+m,idx);
        // Recompute positions on every replay. Variable-length selection,
        // cache growth and peer communication remain outside the graph.
        auto projected=attention_graphs && m==1 ?
            attention_graph.run({x,p},[&](const std::vector<T>& in) {
                return project_qsa(in[0],in[1],sign);
            }) : project_qsa(x,p,sign);
        T q=projected[0],kv=projected[1],query=projected[2],raw=projected[3],gate=projected[4];
        auto append=[&](T chunk,const std::string& key) {
            c10::DeviceGuard guard(chunk.device());
            if(pos) chunk=at::cat({state.at(key),chunk});
            state[key]=chunk;
        };
        T q_peer,kv_peer;
        const bool packet=dual() && coalesce && m==1;
        if(dual()) {
            kv_peer=kv.narrow(1,1,1).contiguous();
            if(!packet) append(attn_io.send(kv_peer,remote()),"kv_peer");
            append(kv.narrow(1,0,1).contiguous(),"kv");
            q_peer=q.narrow(1,8,8).to(bf).contiguous();
            if(!packet) q_peer=attn_io.send(q_peer,remote());
            q=q.narrow(1,0,8).contiguous();
        } else append(kv,"kv");
        if(pos) raw=at::cat({state.at("tail"),raw});
        int size=raw.size(0)/4*4;
        state["tail"]=raw.slice(0,size).clone();
        if(size) {
            T pooled=raw.slice(0,0,size).view({-1,4,128}).to(fp).mean(1).to(bf);
            T keys=rotate(index_operand(rms(pooled.unsqueeze(1),weight("qsa_k_norm"))),
                          at::arange(pos-pos%4,pos-pos%4+size,4,idx)).squeeze(1).to(bf);
            state["keys"]=state.count("keys")?at::cat({state.at("keys"),keys}):keys;
        }
        std::vector<T> result;
        auto select=[&](int start,int end) {
            int count=(pos+end)/4;
            T visible=(p.slice(0,start,end)+1).unsqueeze(1), ids, mask;
            if(count<=512) {
                ids=at::arange(std::min(pos+end,2051),idx).unsqueeze(0).expand({end-start,-1});
                mask=ids<visible;
            } else {
                T scores_q=query.slice(0,start,end), keys=state.at("keys").slice(0,0,count);
                T complete=at::floor_divide(visible,4),score;
                if(ordered) {
                    scores_q=scores_q.contiguous();
                    TORCH_CHECK(keys.is_contiguous() && keys.scalar_type()==bf &&
                                keys.numel()==count*128 && scores_q.numel()==(end-start)*512);
                    score=at::empty({end-start,count},scores_q.options());
                    TORCH_CHECK(!rcptc_qsa_scores(scores_q.data_ptr<float>(),
                        static_cast<const uint16_t*>(keys.data_ptr()),score.data_ptr<float>(),
                        end-start,count,pos+start,stream),"QSA index");
                } else {
                    score=at::matmul(scores_q,keys.t().to(fp)).relu().sum(1);
                    score.masked_fill_(at::arange(count,idx).unsqueeze(0)>=complete,-INFINITY);
                }
                T top=at::argsort(score,true,1,true).slice(1,0,512);
                T body=(top.unsqueeze(2)*4+at::arange(4,idx)).flatten(1);
                T tail=complete*4+at::arange(3,idx);
                ids=at::cat({body,tail},1).clamp_max(pos+m-1);
                mask=at::cat({at::floor_divide(body,4)<complete,tail<visible},1);
            }
            return std::make_pair(ids.contiguous(),mask);
        };
        for(int start=0;start<m;) {
            int end=std::min(start+64,m);
            auto [ids,mask]=select(start,end);
            // TP1 batches two KV heads per query. Pair equal-width sparse
            // tiles on each rank to retain the same BF16 GEMM dimensions.
            // Select them separately so each tile keeps its own causal limit.
            bool paired=dual() && (pos+end)/4>512 && end+64<=m;
            if(paired) {
                auto [next,bits]=select(end,end+64);
                ids=at::cat({ids,next});
                mask=at::cat({mask,bits});
                end+=64;
            }
            auto attend=[&](const T& cache,const T& query,const T& selection,const T& valid) {
                c10::DeviceGuard guard(cache.device());
                int heads=dual()?1:2;
                T gathered=at::empty({end-start,selection.size(1),2,heads,256},cache.options().dtype(bf));
                TORCH_CHECK(cache.is_contiguous() && cache.numel()==(pos+m)*260*heads &&
                            selection.is_contiguous() && selection.device()==cache.device() &&
                            query.device()==cache.device() && valid.device()==cache.device());
                auto fn=dual()?rcptc_selected_head:rcptc_selected_kv;
                TORCH_CHECK(!fn(cache.data_ptr<uint8_t>(),selection.data_ptr<int64_t>(),
                    static_cast<uint16_t*>(gathered.data_ptr()),pos+m,selection.numel(),current()),"gather");
                T qs=query.slice(0,start,end).reshape({-1,heads,8,256}).to(bf);
                T k=gathered.select(2,0).transpose(1,2).transpose(2,3);
                T v=gathered.select(2,1).transpose(1,2);
                T live=valid.unsqueeze(1).unsqueeze(1);
                if(paired) {
                    qs=qs.view({64,2,8,256});
                    k=k.contiguous().view({64,2,256,-1});
                    v=v.contiguous().view({64,2,-1,256});
                    live=live.view({64,2,1,-1});
                } else if(dual()) {
                    // A lone row in TP1 uses strided K/V. Larger tiles
                    // materialize contiguous operands when flattening heads.
                    // Expand a tail without fetching the other rank's cache.
                    qs=qs.expand({-1,2,-1,-1});
                    k=k.expand({-1,2,-1,-1});
                    v=v.expand({-1,2,-1,-1});
                    if(end-start>1) {
                        qs=qs.contiguous();
                        k=k.contiguous();
                        v=v.contiguous();
                    }
                }
                T score=at::matmul(qs,k).to(fp)/16;
                T prob=score.masked_fill(live.logical_not(),-INFINITY).softmax(-1);
                T out=at::matmul(prob.to(bf),v);
                if(dual() && !paired) out=out.narrow(1,0,1);
                return out.reshape({-1,heads*2048});
            };
            if(dual()) {
                T remote_ids,remote_mask;
                if(packet) {
                    // Largest alignment first. Delay publishing the new KV row
                    // until selection is ready, then submit one peer copy.
                    auto packed=attn_io.pack<4>({ids,q_peer,kv_peer,mask},remote());
                    remote_ids=packed[0];
                    q_peer=packed[1];
                    append(packed[2],"kv_peer");
                    remote_mask=packed[3];
                } else {
                    remote_ids=attn_io.send(ids,remote());
                    remote_mask=attn_io.send(mask,remote());
                }
                T second=attend(state.at("kv_peer"),q_peer,remote_ids,remote_mask);
                T first=attend(state.at("kv"),q,ids,mask);
                result.push_back(at::cat({first,attn_io.send(second,x.device())},1));
                remote_attention+=paired?2:1;
                if(paired) paired_tiles+=2;
            } else result.push_back(attend(state.at("kv"),q,ids,mask));
            start=end;
        }
        T o=signed_transform(at::cat(result),sign,fused,true);
        return proj((o*gate.reshape({m,-1}).to(fp).sigmoid()).to(bf),weight("attn_output"));
    }
    T experts(T x,T ends,bool down,const Map& bank) {
        c10::DeviceGuard guard(x.device());
        void* stream=current();
        std::string key=down?"down":"gu";
        int n=(down?2048:1024)/(dual()?2:1),k=down?512:2048,m=x.size(0);
        T code=bank.at(key+"0"),scale=bank.at(key+"1"),table=bank.at(key+"2");
        TORCH_CHECK(ends.device()==x.device() && code.device()==x.device() &&
                    scale.device()==x.device() && table.device()==x.device());
        T a=x.new_empty({m,k},x.options().dtype(at::kChar));
        T s=x.new_empty({m,k/128},x.options().dtype(fp)),y=x.new_empty({m,n});
        TORCH_CHECK(x.scalar_type()==bf && x.is_contiguous() && x.size(1)==k*(down?2:1) &&
                    ends.numel()==256 && code.numel()==256*n*k/2 && table.numel()==65536 &&
                    scale.numel()==256*(n+k/128) && code.is_contiguous() && table.is_contiguous() &&
                    scale.is_contiguous() && code.scalar_type()==at::kByte);
        TORCH_CHECK(!rcptc_transform(static_cast<const uint16_t*>(x.data_ptr()),a.data_ptr<int8_t>(),
                        s.data_ptr<float>(),m,k,down,stream),"transform launch");
        TORCH_CHECK(!rcptc_expert4(ends.data_ptr<int>(),static_cast<const unsigned*>(code.data_ptr()),
            scale.data_ptr<float>(),table.data_ptr<int8_t>(),a.data_ptr<int8_t>(),s.data_ptr<float>(),
            static_cast<uint16_t*>(y.data_ptr()),n,k,m,stream),"expert launch");
        return y;
    }
    std::pair<T,T> read_rows(const T& h,const std::string& p,const std::vector<int64_t>& sizes) {
        if(sizes.size()==1) return hc(h,p);
        // Retain per-request GEMM shapes regardless of the concurrent requests.
        std::vector<T> x,g;
        for(auto& part:h.split_with_sizes(sizes)) {
            auto [v,k]=hc(part,p);
            x.push_back(v);
            g.push_back(k);
        }
        return {at::cat(x),at::cat(g)};
    }
    T routed_step(const T& x,const std::vector<int64_t>& sizes) {
        // Only capture a fixed one-row dispatch. Routing values are device
        // tensors refreshed on each replay. Protected BF16 paths use masks
        // of dynamic size and stay eager.
        if(!graphs || x.size(0)!=1 || !protected_ids.empty()) {
            ++direct;
            return moe(x,sizes);
        }
        if(!moe_graph.warm) ++direct;
        return moe_graph.run({x},[&](const std::vector<T>& in) {
            return std::vector<T>{moe(in[0],sizes)};
        })[0];
    }
    T moe(const T& x,const std::vector<int64_t>& sizes) {
        auto pieces=x.split_with_sizes(sizes);
        std::vector<T> gates;
        for(auto& part:pieces) gates.push_back(proj(part,weight("ffn_gate_inp")).to(fp));
        T logits=gates.size()==1 ? gates[0] : at::cat(gates);
        TORCH_CHECK(logits.size(1)==256);
        T ids=at::argsort(logits,true,1,true).slice(1,0,8).contiguous();
        T order=at::argsort(ids.flatten(),true,0,false);
        T ends=at::zeros({256},x.options().dtype(at::kInt));
        ends.scatter_add_(0,ids.flatten(),at::ones_like(order,ends.options()));
        ends=ends.cumsum(0,at::kInt);
        T src,y;
        if(dual()) {
            T other_src,offsets;
            if(coalesce && x.size(0)==1) {
                // Every one of the eight dispatch slots reads the same row.
                // Keep order locally for the inverse permutation.
                auto packed=moe_io.pack<2>({x,ends},remote());
                offsets=packed[1];
                src=x.expand({8,-1}).contiguous();
                c10::DeviceGuard guard(remote());
                other_src=packed[0].expand({8,-1}).contiguous();
            } else {
                T other=moe_io.send(x,remote()),indices=moe_io.send(order,remote());
                offsets=moe_io.send(ends,remote());
                {
                    c10::DeviceGuard guard(remote());
                    other_src=other.index_select(0,at::floor_divide(indices,8)).contiguous();
                }
                src=x.index_select(0,at::floor_divide(order,8)).contiguous();
            }
            auto left=experts(src,ends,false,w).view({-1,2,256});
            auto right=experts(other_src,offsets,false,peer).view({-1,2,256});
            T right_local=moe_io.send(right,x.device()),left_peer=moe_io.send(left,remote());
            T local=at::cat({left,right_local},2).flatten(1),far;
            {
                c10::DeviceGuard guard(remote());
                far=at::cat({left_peer,right},2).flatten(1);
            }
            T first=experts(local,ends,true,w),second=experts(far,offsets,true,peer);
            y=at::cat({first,moe_io.send(second,x.device())},1);
            ++remote_experts;
        } else {
            src=x.index_select(0,at::floor_divide(order,8)).contiguous();
            y=experts(experts(src,ends,false,w),ends,true,w);
        }
        // All routed quantized projections above share one sorted dispatch.
        // Protected experts must see the original row count of each request.
        if(!protected_ids.empty()) {
            T routed_ids=ids.flatten().index_select(0,order);
            int64_t start=0;
            for(auto size:sizes) {
                for(int e:protected_ids) {
                    T mask=(routed_ids==e)&(order>=start*8)&(order<(start+size)*8);
                    auto gate=proj(src.index({mask}),weight("p"+std::to_string(e))).chunk(2,-1);
                    y.index_put_({mask},proj(at::silu(gate[0])*gate[1],weight("d"+std::to_string(e))));
                }
                start+=size;
            }
        }
        T routed=y.to(fp).index_select(0,order.argsort()).view({-1,8,2048});
        std::vector<T> outputs;
        int64_t start=0;
        for(auto& part:pieces) {
            int64_t n=part.size(0);
            T values=logits.narrow(0,start,n).gather(1,ids.narrow(0,start,n)).softmax(1);
            T total=(values.unsqueeze(2)*routed.narrow(0,start,n)).sum(1);
            auto pair=proj(part,weight("ffn_gate_up_shexp")).chunk(2,-1);
            T shared=proj(at::silu(pair[0])*pair[1],weight("ffn_down_shexp"));
            outputs.push_back(total+shared*proj(part,weight("ffn_gate_shexp")).to(fp).sigmoid());
            start+=n;
        }
        return outputs.size()==1?outputs[0]:at::cat(outputs);
    }
};

// A batch shares routing, projections and the MoE dispatch. Temporal tensors
// are private to each request. A caller may discard the entire candidate.
struct Engine {
    std::array<Layer,40> layers;
    Layer final;
    T emb;
    void* stream;

    explicit Engine(const Bank& bank): emb(bank.at("embed")) {
        TORCH_CHECK(emb.is_cuda() && emb.scalar_type()==bf && emb.size(1)==2048);
        stream=c10::hip::getCurrentHIPStream().stream();
        for(auto& item:bank) {
            std::string name=item.key();
            auto dot=name.find('.');
            if(dot==std::string::npos) {
                final.w[name]=item.value();
            } else {
                int i=std::stoi(name.substr(0,dot));
                auto key=name.substr(dot+1);
                if(key.starts_with("peer.")) {
                    TORCH_CHECK(item.value().is_cuda() && item.value().get_device()==1 &&
                                emb.get_device()==0,"expected GPU 1 for peer tensors");
                    layers.at(i).peer[key.substr(5)]=item.value();
                } else {
                    TORCH_CHECK(item.value().device()==emb.device(),"mixed placement");
                    layers.at(i).w[key]=item.value();
                }
            }
        }
        for(auto& layer:layers)
            TORCH_CHECK(layer.dual()==layers[0].dual() && (!layer.dual() || layer.peer.size()==6),
                        "incomplete tensor parallel bank");
        if(layers[0].dual()) for(int i=0;i<2;++i) {
            int enabled=0;
            TORCH_CHECK(hipDeviceCanAccessPeer(&enabled,i,1-i)==hipSuccess && enabled,
                        "TP2 needs bidirectional peer access");
        }
        for(auto& layer:layers) for(int e=0;e<256;e++)
            if(layer.w.count("p"+std::to_string(e))) layer.protected_ids.push_back(e);
    }

    using State=std::array<Map,40>;
    std::vector<T> step(const std::vector<T>& tokens,const std::vector<int64_t>& pos,
                        std::vector<State>& states,const std::vector<int64_t>& head) {
        stream=current();
        std::vector<int64_t> sizes;
        for(const auto& ids:tokens) sizes.push_back(ids.numel());
        T h=emb.index_select(0,at::cat(tokens).to(emb.device())).unsqueeze(1).expand({-1,4,-1});
        for(int i=0;i<40;++i) {
            Layer& layer=layers[i];
            std::vector<T> rows;
            if(i==1) {
                auto parts=h.split_with_sizes(sizes);
                for(size_t j=0;j<tokens.size();j++) {
                    Layer::Cursor cursor(layer.state,states[j][i]);
                    rows.push_back(layer.ple(parts[j],tokens[j],final.w));
                }
                h=at::cat(rows);
                rows.clear();
            }
            auto [x,g]=layer.read_rows(h,"attn_",sizes);
            auto chunks=x.split_with_sizes(sizes);
            for(size_t j=0;j<tokens.size();j++) {
                Layer::Cursor cursor(layer.state,states[j][i]);
                rows.push_back(i%4==3 ? layer.qsa(chunks[j],pos[j],final.weight("sign"),stream)
                                       : layer.recurrent_step(chunks[j]));
            }
            h=(h+g*at::cat(rows).unsqueeze(1)).to(bf);
            auto [f,w]=layer.read_rows(h,"ffn_",sizes);
            h=(h+w*layer.routed_step(f,sizes).unsqueeze(1)).to(bf);
        }
        auto parts=h.split_with_sizes(sizes);
        std::vector<T> logits(tokens.size());
        for(size_t j=0;j<tokens.size();j++) if(head[j])
            logits[j]=proj(final.hc(parts[j].slice(0,-1),"output_").first,final.weight("lm_head")).to(fp).squeeze(0);
        return logits;
    }
};

std::vector<Bank> batch_impl(Engine& engine,std::vector<T> inputs,std::vector<Bank> prev,
                        std::vector<int64_t> pos,std::vector<int64_t> heads) {
    c10::InferenceMode inference;
    size_t n=inputs.size();
    TORCH_CHECK(n && n<=32768 && n==prev.size() && n==pos.size() && n==heads.size());
    std::vector<Engine::State> states(n);
    int64_t total=0;
    for(size_t j=0;j<n;j++) {
        auto ids=inputs[j];
        total+=ids.numel();
        TORCH_CHECK(ids.device().is_cpu() && ids.dtype()==at::kLong && ids.dim()==1 &&
                    ids.numel()>0 && pos[j]>=0 && pos[j]<=1048576-ids.numel() && total<=32768 &&
                    ids.min().item<int64_t>()>=0 && ids.max().item<int64_t>()<248320);
        for(auto& item:prev[j]) {
            auto name=item.key();
            auto dot=name.find('.');
            TORCH_CHECK(dot!=std::string::npos);
            auto key=name.substr(dot+1);
            T value=item.value();
            TORCH_CHECK(key=="tokens"?value.device().is_cpu():value.device()==engine.emb.device());
            if(key=="gdn") TORCH_CHECK(value.sizes()==at::IntArrayRef({32,128,128}) && value.is_contiguous());
            int i=std::stoi(name.substr(0,dot));
            auto& layer=engine.layers.at(i);
            if(key=="kv_peer" || key=="gdn_peer") TORCH_CHECK(false,"private rank state");
            auto& dst=states[j].at(i);
            if(layer.dual() && (key=="kv" || key=="gdn")) {
                if(key=="kv") TORCH_CHECK(value.dim()==3 && value.size(1)==2 && value.size(2)==260);
                auto halves=value.chunk(2,key=="kv"?1:0);
                dst[key]=halves[0].contiguous();
                dst[key+"_peer"]=transfer(halves[1].contiguous(),layer.remote());
            } else dst[key]=value;
        }
    }
    auto logits=engine.step(inputs,pos,states,heads);
    std::vector<Bank> result(n);
    for(size_t j=0;j<n;j++) {
        for(int i=0;i<40;i++) for(auto& [key,t]:states[j][i]) {
            if(key.ends_with("_peer")) continue;
            auto second=states[j][i].find(key+"_peer");
            if(second!=states[j][i].end())
                t=at::cat({t,transfer(second->second,t.device())},key=="kv"?1:0);
            result[j].insert(std::to_string(i)+"."+key,t);
        }
        if(heads[j]) result[j].insert("logits",logits[j]);
    }
    return result;
}

}

struct rcptc_native::Runner::Impl {
    std::mutex mutex;
    Engine engine;
    std::optional<c10::cuda::CUDAStream> capture_stream;
    int64_t prefill_us=0,decode_us=0;
    bool started=false;
    Impl(Bank bank,bool ordered,bool fused,bool graphs):engine(bank) {
        TORCH_CHECK(!engine.layers[0].dual() || (ordered && !graphs),
                    "TP2 requires ordered QSA, graph capture supports one device");
        if(graphs) capture_stream=c10::hip::getStreamFromPool(false,engine.emb.get_device());
        for(auto& layer:engine.layers) {
            layer.ordered=ordered;
            layer.fused=fused;
            layer.graphs=graphs;
        }
    }
    void fence() {
        if(capture_stream) capture_stream->synchronize();
        if(engine.layers[0].dual()) {
            c10::hip::getCurrentHIPStream(1).synchronize();
            c10::hip::getCurrentHIPStream(0).synchronize();
        }
    }
    // Synchronize only when switching streams at the request boundary.
    struct Scope {
        std::unique_lock<std::mutex> lock;
        c10::DeviceGuard device;
        c10::OptionalStreamGuard stream;
        explicit Scope(Impl& instance):lock(instance.mutex),device(instance.engine.emb.device()) {
            instance.started=true;
            if(instance.capture_stream) {
                c10::hip::getCurrentHIPStream().synchronize();
                stream.reset_stream(*instance.capture_stream);
            }
        }
        ~Scope() {
            if(stream.current_stream()) {
                // Fence even on exceptions. Normal returns have already
                // synchronized via token sampling or the batch boundary.
                (void)hipStreamSynchronize(c10::hip::getCurrentHIPStream().stream());
            }
        }
    };
};

rcptc_native::Runner::Runner(Bank bank,bool ordered,bool fused,bool graphs):
    impl(std::make_unique<Impl>(bank,ordered,fused,graphs)) {}
rcptc_native::Runner::~Runner()=default;
void rcptc_native::Runner::enable_bf16_index() {
    std::lock_guard<std::mutex> lock(impl->mutex);
    TORCH_CHECK(!impl->started,"cannot change index precision after first use");
    TORCH_CHECK(impl->engine.layers[0].ordered,"BF16 index requires ordered QSA");
    for(auto& layer:impl->engine.layers) layer.bf16_index=true;
}
void rcptc_native::Runner::configure(bool attention_graphs,bool coalesce) {
    std::lock_guard<std::mutex> lock(impl->mutex);
    TORCH_CHECK(!impl->started,"cannot change execution policy after first use");
    TORCH_CHECK(!coalesce || impl->engine.layers[0].dual(),"peer coalescing requires TP2");
    if(attention_graphs && !impl->capture_stream)
        impl->capture_stream=c10::hip::getStreamFromPool(false,impl->engine.emb.get_device());
    for(auto& layer:impl->engine.layers) {
        layer.attention_graphs=attention_graphs;
        layer.coalesce=coalesce;
    }
}
std::vector<Bank> rcptc_native::Runner::batch(std::vector<T> inputs,std::vector<Bank> prev,
            std::vector<int64_t> pos,std::vector<int64_t> heads) {
    Impl::Scope scope(*impl);
    auto result=batch_impl(impl->engine,std::move(inputs),std::move(prev),pos,heads);
    impl->fence();
    return result;
}
std::vector<int64_t> rcptc_native::Runner::stats() {
    std::lock_guard<std::mutex> lock(impl->mutex);
    int64_t attn=0,gdn_calls=0,moe_calls=0,bytes=0;
    int64_t qgraphs=0,qreplay=0,dgraphs=0,dreplay=0,extra_us=0;
    int64_t count=0,replays=0,qsa=0,gdn=0,moe=0,capture_us=0,direct=0,paired=0;
    for(auto& layer:impl->engine.layers) {
        count+=bool(layer.moe_graph.graph);
        replays+=layer.moe_graph.replays;
        qsa+=layer.remote_attention;
        gdn+=layer.remote_scan;
        moe+=layer.remote_experts;
        capture_us+=layer.moe_graph.capture_us;
        direct+=layer.direct;
        paired+=layer.paired_tiles;
        const auto& g=layer.attention_graph;
        bool attention=layer.w.count("qsa_qk")!=0;
        (attention?qgraphs:dgraphs)+=bool(g.graph);
        (attention?qreplay:dreplay)+=g.replays;
        extra_us+=g.capture_us;
        attn+=layer.attn_io.calls;
        gdn_calls+=layer.scan_io.calls;
        moe_calls+=layer.moe_io.calls;
        bytes+=layer.scan_io.bytes+layer.attn_io.bytes+layer.moe_io.bytes;
    }
    return {count,replays,impl->prefill_us,impl->decode_us,qsa,gdn,moe,capture_us,direct,paired,
            qgraphs,qreplay,dgraphs,dreplay,extra_us,attn,gdn_calls,moe_calls,bytes};
}
std::tuple<T,T> rcptc_native::Runner::run(T prompt,int64_t limit,int64_t chunk,bool trace) {
    c10::InferenceMode inference;
    TORCH_CHECK(!trace || limit<=256,"logit traces are limited to 256 steps");
    TORCH_CHECK(prompt.device().is_cpu() && prompt.dtype()==at::kLong && prompt.dim()==1 &&
                prompt.numel()>0 && limit>0 && limit<=1048576 && chunk>0 && chunk<=32768 &&
                prompt.numel()<=1048576-limit && prompt.min().item<int64_t>()>=0 &&
                prompt.max().item<int64_t>()<248320,"invalid generation bounds");
    Impl::Scope scope(*impl);
    Engine& engine=impl->engine;
    std::vector<Engine::State> states(1);
    using Clock=std::chrono::steady_clock;
    auto begin=Clock::now(),first=begin;
    std::vector<T> values;
    T logits;
    int64_t pos=0;
    auto step=[&](const T& ids,bool head) {
        logits=engine.step({ids},{pos},states,{head})[0];
        pos+=ids.numel();
    };
    for(int64_t i=0;i<prompt.numel();i+=chunk)
        step(prompt.slice(0,i,i+chunk),i+chunk>=prompt.numel());
    std::vector<int64_t> out;
    for(int64_t i=0;i<limit;i++) {
        auto token=logits.argmax().item<int64_t>();
        if(!i) first=Clock::now();
        if(trace) values.push_back(logits);
        out.push_back(token);
        if(token==248044 || token==248046 || i+1==limit) break;
        step(at::tensor({token},prompt.options()),true);
    }
    impl->prefill_us=std::chrono::duration_cast<std::chrono::microseconds>(first-begin).count();
    impl->decode_us=std::chrono::duration_cast<std::chrono::microseconds>(Clock::now()-first).count();
    if(trace) logits=at::stack(values);
    impl->fence();
    return {at::tensor(out,prompt.options()),logits};
}
std::tuple<T,T> rcptc_native::generate(Bank bank,T prompt,int64_t limit,int64_t chunk) {
    return Runner(bank,false,false,false).run(prompt,limit,chunk,false);
}
static std::vector<Bank> legacy_batch(Bank bank,std::vector<T> ids,std::vector<Bank> prev,
                      std::vector<int64_t> pos,std::vector<int64_t> heads) {
    return rcptc_native::Runner(bank,false,false,false).batch(ids,prev,pos,heads);
}
TORCH_LIBRARY(rcptc_native,m) {
    m.class_<rcptc_native::Runner>("Runner")
        .def(torch::init<Bank,bool,bool,bool>())
        .def("enable_bf16_index",&rcptc_native::Runner::enable_bf16_index)
        .def("configure",&rcptc_native::Runner::configure)
        .def("run",&rcptc_native::Runner::run)
        .def("batch",&rcptc_native::Runner::batch)
        .def("stats",&rcptc_native::Runner::stats);
    m.def("batch(Dict(str, Tensor) weights, Tensor[] inputs, Dict(str, Tensor)[] states, int[] positions, int[] heads) -> Dict(str, Tensor)[]",&legacy_batch);
    m.def("generate(Dict(str, Tensor) weights, Tensor prompt, int limit, int chunk) -> (Tensor, Tensor)",&rcptc_native::generate);
}
