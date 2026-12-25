// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "pool.hpp"
#include <array>
#include <cstdint>
#include <cstdlib>
#include <string>

namespace direct {
// Resolve at engine creation. A graph always replays the same launch shapes.
// Auto selects precompiled variants only; explicit 0/1 overrides are per kernel.
struct KernelRegistry {
    enum class Mode { automatic, off, on };
    enum class Kind { gu, down, hc, qsa };
    struct Rule { Kind kind; const char* name; Mode mode; };
    bool automatic=false;
    std::array<Rule,4> rules{{
        {Kind::gu,"RCPTC_GU_REUSE",Mode::automatic},
        {Kind::down,"RCPTC_REGISTER_DOWN8",Mode::automatic},
        {Kind::hc,"RCPTC_HC_PACK",Mode::automatic},
        {Kind::qsa,"RCPTC_QSA_PAIR",Mode::automatic}
    }};
    // A token ID and the selected BF16 PLE features stay live while the
    // entire outer chunk traverses the model. Keep the old reserve for
    // smaller requests, which also covers arena alignment.
    static constexpr size_t input_bytes(int rows) {
        return size_t(rows)*(sizeof(int)+2048*sizeof(uint16_t));
    }
    static constexpr size_t input_reserve(int rows) {
        return std::max(size_t(8)<<20,input_bytes(rows));
    }
    int trunk=0;
    int fixed_width=0;
    static int parse_trunk(const std::string& value) {
        if(value.empty() || value=="0") return 0;
        for(int i=128;i<=1024;i*=2) if(value==std::to_string(i)) return i;
        throw std::invalid_argument("RCPTC_TRUNK_ROWS expects 128, 256, 512 or 1024");
    }
    static KernelRegistry environment() {
        KernelRegistry reg;
        auto read=[](const char* name) -> std::string {
            auto p=std::getenv(name);
            return p?p:"";
        };
        auto mode=read("RCPTC_REGISTRY");
        require(mode.empty() || mode=="off" || mode=="auto","RCPTC_REGISTRY expects off or auto");
        reg.automatic=mode=="auto";
        for(auto& rule:reg.rules) {
            auto value=read(rule.name);
            if(value.empty()) continue;
            require(value=="0" || value=="1",rule.name);
            rule.mode=value=="1"?Mode::on:Mode::off;
        }
        reg.trunk=parse_trunk(read("RCPTC_TRUNK_ROWS"));
        auto width=read("RCPTC_DFLASH_WIDTH");
        require(width.empty() || width=="4" || width=="6" || width=="8" || width=="0",
                "RCPTC_DFLASH_WIDTH expects 0, 4, 6 or 8");
        reg.fixed_width=width.empty()?0:width[0]-'0';
        return reg;
    }
    bool choose(Kind kind,bool supported,bool preferred) const {
        const auto& rule=rules[static_cast<unsigned>(kind)];
        return supported && (rule.mode==Mode::on || (rule.mode==Mode::automatic && automatic && preferred));
    }
    bool gu(bool local,int m) const { return choose(Kind::gu,local,m>=4); }
    bool registers(bool local,int m,bool verify) const {
        return choose(Kind::down,local && m==8 && verify,true);
    }
    bool hc(int m) const {return choose(Kind::hc,true,m>=16);}
    bool pack_hc(int m,bool strict) const {
        return choose(Kind::hc,true,m==1 || strict || m>=16);
    }
    bool pair(int m,int bound) const {return choose(Kind::qsa,m>=2,m>=16 && bound>=512);}
    bool trial(int m,bool local,bool int8_hc) const {
        if(!automatic || m<4) return false;
        auto flexible=[&](Kind k) {return rules[static_cast<unsigned>(k)].mode==Mode::automatic;};
        return (local && (flexible(Kind::gu) || (m==8 && flexible(Kind::down)))) ||
               (int8_hc && flexible(Kind::hc));
    }
    int piece(int m,bool prefill,bool staging) const {
        if(!prefill) return m;
        int span=trunk?trunk:(automatic && staging?512:m);
        return std::min(m,span);
    }
};

// One independent trial per request and physical verification width. A trial
// compares whole kernel sets using completed work. No synthetic invocations,
// graph construction, model changes or statistics shared across requests.
struct KernelTrial {
    struct Estimate { int calls=0; double us=0; };
    std::array<Estimate,2> variants{};
    bool select() const {
        const auto& base=variants[0];
        const auto& candidate=variants[1];
        if(base.calls<2 || candidate.calls<2) return base.calls>candidate.calls;
        bool faster=candidate.us<base.us;
        return (base.calls+candidate.calls)%16==0?!faster:faster;
    }
    void observe(bool candidate,int64_t elapsed_us) {
        if(elapsed_us<=0) return;
        auto& stat=variants[candidate];
        stat.us+=(stat.calls?0.25:1.0)*(double(elapsed_us)-stat.us);
        stat.calls++;
    }
};

// Flip only automatic dispatch during capture or eager submission. Explicit
// overrides and the request's prefill policy are unaffected.
struct KernelScope {
    KernelRegistry& registry;
    bool previous;
    KernelScope(KernelRegistry& registry,bool candidate):
        registry(registry),previous(registry.automatic) {
        registry.automatic=previous && candidate;
    }
    ~KernelScope() {registry.automatic=previous;}
};
}
