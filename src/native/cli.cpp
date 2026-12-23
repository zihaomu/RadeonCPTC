// SPDX-License-Identifier: Apache-2.0
// Trusted Qwen4-35B-A3B text checkpoints. The mapped PLE table is borrowed
// until the last generation has completed. No Python interpreter is started.
#include "generate.hpp"
#include "../rad.hpp"
#include <hip/hip_runtime_api.h>
#include <charconv>
#include <string_view>
#include <cstring>
#include <iostream>
#include <sstream>

namespace {
using T = at::Tensor;
using rcptc_native::Bank;
using rcptc::Record;
const c10::Device gpu(at::kCUDA,0);
constexpr auto bf=at::kBFloat16;
constexpr auto fp=at::kFloat;

T view(const rcptc::Plane& p) {
    auto dtype=[](unsigned type) {
        switch(type) {
        case 1: return fp;
        case 2: return at::kHalf;
        case 3: return bf;
        case 4: return at::kFloat8_e4m3fn;
        case 8: return at::kChar;
        case 12: return at::kLong;
        case 19: case 24: case 26: return at::kByte;
        default: throw std::invalid_argument("unsupported RAD plane");
        }
    }(p.type);
    auto bytes=c10::elementSize(dtype);
    TORCH_CHECK(p.bytes && p.bytes%bytes==0);
    return at::from_blob(const_cast<unsigned char*>(p.data),{int64_t(p.bytes/bytes)},dtype);
}

T dense(const Record& r) {
    std::vector<int64_t> shape(r.shape.begin(),r.shape.end());
    auto plane=[&](int i) {return view(r.planes.at(i)).to(gpu);};
    if(r.scheme=="plain") return plane(0).view(shape);
    TORCH_CHECK(shape.size()==2);
    auto n=shape[0],k=shape[1];
    TORCH_CHECK(n>0 && n<=248320 && k>0 && k<=16384);
    T w;
    if(r.scheme=="affine" && r.planes.size()==2) {
        T scale=plane(1).to(fp).view({n,-1,1});
        w=(plane(0).to(fp).view({n,scale.size(1),-1})*scale).view(shape);
    } else {
        TORCH_CHECK(r.scheme=="trellis" && r.planes.size()==5 && n%256==0);
        T bytes=plane(0), table=plane(2);
        int bits=bytes.numel()*8/(n*k);
        TORCH_CHECK(bits>=3 && bits<=5 && bytes.numel()*8==n*k*bits &&
                    bytes.scalar_type()==at::kByte && table.numel()==65536);
        T data=at::constant_pad_nd(bytes.view({n,-1}).to(at::kInt),{0,1},0);
        T bit=at::arange(k,data.options().dtype(at::kLong))*bits;
        T offset=at::floor_divide(bit,8);
        T word=at::bitwise_or(data.index_select(1,offset),
                              at::bitwise_left_shift(data.index_select(1,offset+1),8));
        T code=at::bitwise_and(at::bitwise_right_shift(word,at::remainder(bit,8)),(1<<bits)-1)
                   .view({-1,256,k});
        T state=code.clone();
        for(int j=1;j*bits<16;j++)
            state+=at::bitwise_left_shift(code.roll({j},{1}),bits*j);
        w=table.index_select(0,at::bitwise_and(state,65535).flatten()).to(fp).view(shape);
        w=w*plane(1).view({n,1});
        w=(w.view({n,-1,128})*plane(4).view({1,k/128,1})).view(shape);
    }
    if(r.transform=="fwht128") {
        for(int j=1;j<128;j*=2) {
            auto halves=w.view({-1,2,j}).unbind(1);
            w=at::stack({halves[0]+halves[1],halves[0]-halves[1]},1);
        }
        w=w.view(shape);
    } else TORCH_CHECK(r.transform.empty());
    return w.to(bf);
}

void experts(const rcptc::Rad& rad,Bank& bank,const std::string& src,
             const std::string& dst,const T& cptc,bool dual) {
    for(bool down:{false,true}) {
        int n=down?2048:1024, k=down?512:2048;
        T code=at::zeros({256,n,k/2},at::kByte);
        T scale=at::zeros({256,n+k/128},fp);
        T table;
        for(int e=0;e<256;e++) {
            std::string id=std::to_string(e);
            auto& r=rad.get(src+(down?"ffn_down_exps.":"ffn_gate_up_exps.")+id+".weight");
            TORCH_CHECK(r.shape.size()==2 && r.shape[0]==unsigned(n) && r.shape[1]==unsigned(k));
            if(down) TORCH_CHECK(bank.contains(dst+"p"+id)==(r.scheme=="plain"));
            if(r.scheme=="plain") {
                TORCH_CHECK(r.planes.at(0).type==3);
                bank.insert(dst+(down?"d":"p")+id,dense(r));
                continue;
            }
            TORCH_CHECK(r.scheme==(down?"cptc16q5":"trellis") && r.transform=="fwht128"
                        && r.planes.size()==5);
            auto& p=r.planes;
            auto& v=p[0];
            TORCH_CHECK(view(v).scalar_type()==at::kByte && v.bytes==size_t(n*k/2) &&
                        p[1].type==1 && p[1].bytes==sizeof(float)*n &&
                        p[4].type==1 && p[4].bytes==sizeof(float)*(k/128) && p[2].type==8);
            std::memcpy(code.data_ptr<uint8_t>()+e*v.bytes,v.data,v.bytes);
            auto s=scale.data_ptr<float>()+e*(n+k/128);
            std::memcpy(s,p[1].data,p[1].bytes);
            std::memcpy(s+n,p[4].data,p[4].bytes);
            if(!down) {
                TORCH_CHECK(p[2].bytes==65536);
                if(!table.defined()) table=view(p[2]);
                else TORCH_CHECK(!std::memcmp(table.data_ptr(),p[2].data,65536));
            }
        }
        for(int rank=0;rank<(dual?2:1);rank++) {
            c10::Device device(at::kCUDA,rank);
            std::string prefix=dst+(rank?"peer.":"")+(down?"down":"gu");
            auto shard=[&](const T& t) {
                if(!dual) return t;
                auto rows=t.view({256,down?1:2,down?2048:512,-1});
                return rows.chunk(2,2)[rank].contiguous().view({256,n/2,-1});
            };
            T scales=scale;
            if(dual) scales=at::cat({shard(scale.narrow(1,0,n)).squeeze(2),
                                     scale.narrow(1,n,k/128)},1);
            bank.insert(prefix+"0",shard(code).to(device));
            bank.insert(prefix+"1",scales.to(device));
            bank.insert(prefix+"2",(down?cptc:table).to(device));
        }
    }
}

Bank load(const rcptc::Rad& rad,bool dual) {
    Bank bank;
    bank.insert("embed",dense(rad.get("token_embd.weight")));
    bank.insert("lm_head",dense(rad.get("output.weight")));
    for(std::string name:{"output_hc_norm","output_hc_up","output_hc_down"})
        bank.insert(name,dense(rad.get(name+".weight")));
    constexpr uint32_t signs[]={0xa80e5d37,0xa09eeca0,0x74da0220,0x1e739660,
                               0x63a4ec35,0x42061f18,0x392919a2,0xb850ed2e};
    T sign=at::empty({256},fp);
    for(int i=0;i<256;i++) sign.data_ptr<float>()[i]=((signs[i/32]>>(i%32))&1)?-1:1;
    bank.insert("sign",sign.to(gpu));
    T cptc=at::empty({65536},at::kChar);
    for(int i=0;i<65536;i++) cptc.data_ptr<int8_t>()[i]=rcptc::level(i);

    auto& ple=rad.get("blk.1.ple_ngram.weight");
    TORCH_CHECK(ple.scheme=="affine" && ple.planes.size()==2 && ple.planes[0].type==4);
    bank.insert("table",view(ple.planes[0]).view(at::kByte).view({-1,128}));
    bank.insert("ple_scale",view(ple.planes[1]).to(fp).squeeze(0));
    for(std::string key:{"mult","vocab","offset"}) {
        std::string field=key=="vocab"?"vocab_sizes":key=="offset"?"offsets":"mult";
        auto& r=rad.get("blk.1.ple_"+field);
        TORCH_CHECK(r.scheme=="plain" && r.planes.at(0).type==12);
        bank.insert(key,view(r.planes[0]));
    }
    for(int i=0;i<40;i++) {
        auto dst=std::to_string(i)+".",src="blk."+dst;
        auto add=[&](std::string name,bool suffix=true) {
            bank.insert(dst+name,dense(rad.get(src+name+(suffix?".weight":""))));
        };
        for(auto k:{"ffn_gate_inp","ffn_gate_shexp","ffn_gate_up_shexp","ffn_down_shexp"}) add(k);
        for(std::string p:{"attn_","ffn_"})
            for(auto k:{"hc_norm","hc_down","hc_up","hc_inject"}) add(p+k);
        if(i%4==3) {
            for(auto k:{"attn_qg","attn_k","attn_v","attn_k_norm","attn_q_norm","attn_output",
                        "qsa_k_norm","qsa_q_norm","qsa_qk"}) add(k);
        } else {
            for(auto k:{"ssm_ab","ssm_conv1d","ssm_inz","ssm_norm","ssm_out"}) add(k);
            add("ssm_a_log",false);
            add("ssm_dt.bias",false);
        }
        if(i==1) for(auto k:{"ple_conv","ple_key","ple_value","ple_norm_key","ple_norm_query",
                            "ple_norm_conv"}) add(k);
        experts(rad,bank,src,dst,cptc,dual);
    }
    return bank;
}

int64_t number(std::string_view text,int min,int max) {
    int64_t value;
    auto end=text.data()+text.size();
    auto result=std::from_chars(text.data(),end,value);
    if(result.ec!=std::errc() || result.ptr!=end || value<min || value>max)
        throw std::invalid_argument("invalid integer or out of range");
    return value;
}
}

int main(int argc,char** argv) try {
    bool help=argc==2 && std::string_view(argv[1])=="--help";
    if(help || argc<2) {
        std::cerr<<"Usage: rcptc-qwen4 MODEL.rad [max-new=16] [chunk=2048]\n"
                    "  [--ordered-qsa] [--bf16-index] [--fused] [--moe-graphs] [--attention-graphs] [--tp2] [--coalesce] [--stats]\n"
                    "Read whitespace-separated token IDs, one request per line.\n";
        return help?0:2;
    }
    bool ordered=false,bf16_index=false,fused=false,graphs=false,attention=false,coalesce=false,dual=false,stats=false;
    int limit=16,chunk=2048,pos=0;
    for(int i=2;i<argc;i++) {
        std::string_view arg(argv[i]);
        if(arg=="--ordered-qsa") ordered=true;
        else if(arg=="--fused") fused=true;
        else if(arg=="--moe-graphs") graphs=true;
        else if(arg=="--attention-graphs") attention=true;
        else if(arg=="--bf16-index") bf16_index=true;
        else if(arg=="--coalesce") coalesce=true;
        else if(arg=="--tp2") dual=true;
        else if(arg=="--stats") stats=true;
        else if(pos++==0) limit=number(arg,1,1048576);
        else if(pos==2) chunk=number(arg,1,32768);
        else throw std::invalid_argument("too many CLI arguments");
    }
    if(dual && graphs) throw std::invalid_argument("MoE graphs require TP1");
    if(!dual && coalesce) throw std::invalid_argument("coalescing requires TP2");
    c10::InferenceMode inference;
    for(int i=0;i<(dual?2:1);i++) {
        hipDeviceProp_t props{};
        TORCH_CHECK(hipGetDeviceProperties(&props,i)==hipSuccess &&
                    std::string_view(props.gcnArchName).starts_with("gfx1201"),"gfx1201 required");
    }
    rcptc::Rad file(argv[1]);
    rcptc_native::Runner runner(load(file,dual),ordered||dual||bf16_index,fused,graphs);
    if(bf16_index) runner.enable_bf16_index();
    runner.configure(attention,coalesce);
    std::string line;
    while(std::getline(std::cin,line)) {
        std::istringstream in(line);
        std::string field;
        std::vector<int64_t> ids;
        while(in>>field) {
            if(ids.size()>=size_t(1048576-limit)) throw std::length_error("context limit");
            ids.push_back(number(field,0,248319));
        }
        auto [out,logits]=runner.run(at::tensor(ids,at::kLong),limit,chunk,false);
        auto data=out.data_ptr<int64_t>();
        auto last=data[out.numel()-1];
        std::cout<<"{\"input_tokens\":"<<ids.size()<<",\"ids\":[";
        for(int i=0;i<out.numel();i++) std::cout<<(i?",":"")<<data[i];
        std::cout<<"],\"stop\":\""<<((last==248044 || last==248046)?"eos":"length")<<"\"";
        if(stats) {
            auto counters=runner.stats();
            const char* names[]={"graphs","replays","prefill_us","decode_us",
                                 "peer_qsa_tiles","peer_gdn","peer_moe",
                                 "capture_us","direct_moe","paired_qsa_tiles",
                                 "qsa_graphs","qsa_replays","gdn_graphs","gdn_replays",
                                 "attention_capture_us","qsa_copies","gdn_copies","moe_copies",
                                 "peer_bytes"};
            TORCH_CHECK(counters.size()==std::size(names),"counter layout mismatch");
            for(size_t i=0;i<counters.size();++i)
                std::cout<<",\""<<names[i]<<"\":"<<counters[i];
        }
        std::cout<<"}"<<std::endl;
    }
    return 0;
} catch(const std::exception& e) {
    std::cerr<<e.what()<<'\n';
    return 1;
}
