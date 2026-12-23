// SPDX-License-Identifier: Apache-2.0
// Independent TP1 Qwen4 executor. The caller prepares a trusted tensor bank once.
// All decode steps, including sparse selection and sampling, run in C++.
#include "generate.hpp"
#include <torch/library.h>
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
T pack(const T& kv,const T& sign) {
    T z=fwht(kv.transpose(1,2)*sign), peak=z.abs().amax(-1,true);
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
struct Layer {
    Map w, state;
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
    T delta(const T& x,void* stream) {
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
        T cur=state.count("gdn")?state.at("gdn").clone():qk.new_zeros({32,128,128});
        T o=qk.new_empty({n,4096});
        TORCH_CHECK(v.numel()==n*4096 && d.numel()==n*32 && beta.numel()==n*32 &&
                    cur.numel()==32*128*128 && qk.is_contiguous() && d.is_contiguous() &&
                    beta.is_contiguous() && cur.is_contiguous());
        TORCH_CHECK(!rcptc_gdn(qk.data_ptr<float>(),v.data_ptr<float>(),d.data_ptr<float>(),
            beta.data_ptr<float>(),cur.data_ptr<float>(),o.data_ptr<float>(),n,stream),"GDN launch");
        state["gdn"]=cur;
        o=o.view({-1,32,128});
        o=o*at::rsqrt(o.square().mean(-1,true)+1.e-6)*weight("ssm_norm");
        return proj((o.flatten(1)*z.slice(1,8192).to(fp).sigmoid()).to(bf),weight("ssm_out"));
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
        auto qg=proj(x,weight("attn_qg")).view({m,16,512}).chunk(2,-1);
        T q=fwht(rotate(rms(qg[0],weight("attn_q_norm")),p)*sign);
        T k=rotate(rms(proj(x,weight("attn_k")).view({m,2,256}),weight("attn_k_norm")),p);
        T v=proj(x,weight("attn_v")).view({m,2,256});
        T kv=pack(at::stack({k,v},1).to(bf),sign);
        if(pos) kv=at::cat({state.at("kv"),kv});
        state["kv"]=kv;
        T qk=proj(x,weight("qsa_qk")).view({m,5,128});
        T query=rotate(rms(qk.slice(1,0,4),weight("qsa_q_norm")),p);
        T raw=qk.select(1,4);
        if(pos) raw=at::cat({state.at("tail"),raw});
        int size=raw.size(0)/4*4;
        state["tail"]=raw.slice(0,size).clone();
        if(size) {
            T pooled=raw.slice(0,0,size).view({-1,4,128}).to(fp).mean(1).to(bf);
            T keys=rotate(rms(pooled.unsqueeze(1),weight("qsa_k_norm")),
                          at::arange(pos-pos%4,pos-pos%4+size,4,idx)).squeeze(1).to(bf);
            state["keys"]=state.count("keys")?at::cat({state.at("keys"),keys}):keys;
        }
        std::vector<T> result;
        for(int start=0;start<m;start+=64) {
            int end=std::min(start+64,m), count=(pos+end)/4;
            T visible=(p.slice(0,start,end)+1).unsqueeze(1), ids, mask;
            if(count<=512) {
                ids=at::arange(std::min(pos+end,2051),idx).unsqueeze(0).expand({end-start,-1});
                mask=ids<visible;
            } else {
                T score=at::matmul(query.slice(0,start,end),state.at("keys").slice(0,0,count).t().to(fp)).relu().sum(1);
                T complete=at::floor_divide(visible,4);
                score.masked_fill_(at::arange(count,idx).unsqueeze(0)>=complete,-INFINITY);
                T top=at::argsort(score,true,1,true).slice(1,0,512);
                T body=(top.unsqueeze(2)*4+at::arange(4,idx)).flatten(1);
                T tail=complete*4+at::arange(3,idx);
                ids=at::cat({body,tail},1).clamp_max(pos+m-1);
                mask=at::cat({at::floor_divide(body,4)<complete,tail<visible},1);
            }
            ids=ids.contiguous();
            T gathered=x.new_empty({end-start,ids.size(1),2,2,256});
            TORCH_CHECK(kv.is_contiguous() && kv.numel()==(pos+m)*520 && x.scalar_type()==bf);
            TORCH_CHECK(!rcptc_selected_kv(kv.data_ptr<uint8_t>(),ids.data_ptr<int64_t>(),
                  static_cast<uint16_t*>(gathered.data_ptr()),pos+m,ids.numel(),stream),"gather launch");
            T qs=q.slice(0,start,end).reshape({-1,2,8,256}).to(bf);
            T score=at::matmul(qs,gathered.select(2,0).transpose(1,2).transpose(2,3)).to(fp)/16;
            T prob=score.masked_fill(mask.logical_not().unsqueeze(1).unsqueeze(1),-INFINITY).softmax(-1);
            result.push_back(at::matmul(prob.to(bf),gathered.select(2,1).transpose(1,2)).reshape({-1,4096}));
        }
        T o=(fwht(at::cat(result)).view({-1,16,256})*sign).view({m,4096});
        return proj((o*qg[1].reshape({m,-1}).to(fp).sigmoid()).to(bf),weight("attn_output"));
    }
    T experts(T x,T ends,bool down,void* stream) {
        std::string key=down?"down":"gu";
        int n=down?2048:1024,k=down?512:2048,m=x.size(0);
        T code=weight(key+"0"),scale=weight(key+"1"),table=weight(key+"2");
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
    T moe(const T& x,void* stream,const std::vector<int64_t>& sizes) {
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
        T src=x.index_select(0,at::floor_divide(order,8)).contiguous();
        T gu=experts(src,ends,false,stream), y=experts(gu,ends,true,stream);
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
                TORCH_CHECK(item.value().device()==emb.device(),"mixed placement");
                layers.at(i).w[name.substr(dot+1)]=item.value();
            }
        }
        for(auto& layer:layers) for(int e=0;e<256;e++)
            if(layer.w.count("p"+std::to_string(e))) layer.protected_ids.push_back(e);
    }

    using State=std::array<Map,40>;
    std::vector<T> step(const std::vector<T>& tokens,const std::vector<int64_t>& pos,
                        std::vector<State>& states,const std::vector<int64_t>& head) {
        std::vector<int64_t> sizes;
        for(const auto& ids:tokens) sizes.push_back(ids.numel());
        T h=emb.index_select(0,at::cat(tokens).to(emb.device())).unsqueeze(1).expand({-1,4,-1});
        for(int i=0;i<40;++i) {
            Layer& layer=layers[i];
            std::vector<T> rows;
            if(i==1) {
                auto parts=h.split_with_sizes(sizes);
                for(size_t j=0;j<tokens.size();j++) {
                    layer.state.swap(states[j][i]);
                    rows.push_back(layer.ple(parts[j],tokens[j],final.w));
                    layer.state.swap(states[j][i]);
                }
                h=at::cat(rows);
                rows.clear();
            }
            auto [x,g]=layer.read_rows(h,"attn_",sizes);
            auto chunks=x.split_with_sizes(sizes);
            for(size_t j=0;j<tokens.size();j++) {
                layer.state.swap(states[j][i]);
                rows.push_back(i%4==3 ? layer.qsa(chunks[j],pos[j],final.weight("sign"),stream)
                                       : layer.delta(chunks[j],stream));
                layer.state.swap(states[j][i]);
            }
            h=(h+g*at::cat(rows).unsqueeze(1)).to(bf);
            auto [f,w]=layer.read_rows(h,"ffn_",sizes);
            h=(h+w*layer.moe(f,stream,sizes).unsqueeze(1)).to(bf);
        }
        auto parts=h.split_with_sizes(sizes);
        std::vector<T> logits(tokens.size());
        for(size_t j=0;j<tokens.size();j++) if(head[j])
            logits[j]=proj(final.hc(parts[j].slice(0,-1),"output_").first,final.weight("lm_head")).to(fp).squeeze(0);
        return logits;
    }
};

std::vector<Bank> batch(Bank bank,std::vector<T> inputs,std::vector<Bank> prev,
                        std::vector<int64_t> pos,std::vector<int64_t> heads) {
    c10::InferenceMode inference;
    c10::DeviceGuard guard(bank.at("embed").device());
    Engine engine(bank);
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
            states[j].at(std::stoi(name.substr(0,dot)))[key]=value;
        }
    }
    auto logits=engine.step(inputs,pos,states,heads);
    std::vector<Bank> result(n);
    for(size_t j=0;j<n;j++) {
        for(int i=0;i<40;i++) for(auto& [key,t]:states[j][i])
            result[j].insert(std::to_string(i)+"."+key,t);
        if(heads[j]) result[j].insert("logits",logits[j]);
    }
    return result;
}

}

std::tuple<T,T> rcptc_native::generate(Bank bank,T prompt,int64_t limit,int64_t chunk) {
    c10::InferenceMode inference;
    TORCH_CHECK(prompt.device().is_cpu() && prompt.dtype()==at::kLong && prompt.dim()==1 &&
                prompt.numel()>0 && limit>0 && limit<=1048576 && chunk>0 && chunk<=32768 &&
                prompt.numel()<=1048576-limit && prompt.min().item<int64_t>()>=0 &&
                prompt.max().item<int64_t>()<248320,"invalid generation bounds");
    c10::DeviceGuard guard(bank.at("embed").device());
    Engine engine(bank);
    std::vector<Engine::State> states(1);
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
        out.push_back(token);
        if(token==248044 || token==248046 || i+1==limit) break;
        step(at::tensor({token},prompt.options()),true);
    }
    return {at::tensor(out,prompt.options()),logits};
}
TORCH_LIBRARY(rcptc_native,m) {
    m.def("batch(Dict(str, Tensor) weights, Tensor[] inputs, Dict(str, Tensor)[] states, int[] positions, int[] heads) -> Dict(str, Tensor)[]",&batch);
    m.def("generate(Dict(str, Tensor) weights, Tensor prompt, int limit, int chunk) -> (Tensor, Tensor)",&rcptc_native::generate);
}
