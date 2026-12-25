// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "pool.hpp"
#include <array>
#include <cstdint>

namespace direct {
// One controller per request, so short replies and unrelated agents never
// donate acceptance histories to each other. Width includes the anchor.
// All samples are real decoder calls. Calibration consumes no extra tokens.
struct WidthPolicy {
    struct Window {
        int calls=0,tokens=0;
        int64_t us=0;
        double yield=0,cost=0;
    };
    std::array<Window,9> stats{};
    int samples=0,probe=0;
    int choose(int max_width,int remaining) const {
        require(max_width>=2 && max_width<=8 && remaining>0,"invalid verification budget");
        // A DFlash2 pass is non-causal and always drafts an entire block.
        // A pair would pay for seven drafts for a single speculative token.
        int middle=max_width==8?4:2;
        int widths[]={max_width,middle,1};
        int best=1,alternative[2]{},n=0;
        for(int width:widths) {
            if(width>remaining) continue;
            auto& w=stats[width];
            if(!w.calls) return width;
            auto& b=stats[best];
            if(w.yield*b.cost>b.yield*w.cost || !b.calls) best=width;
        }
        // Refresh alternatives even after a prompt changes from code to prose.
        if(samples && samples%12==0) {
            for(int width:widths) {
                if(width!=best && width<=remaining && (!n || width!=alternative[n-1]))
                    alternative[n++]=width;
            }
            if(n) return alternative[probe%n];
        }
        return best;
    }
    void observe(int width,int emitted,int64_t elapsed_us) {
        require(width>=1 && width<=8 && emitted>0 && emitted<=width,"invalid verification outcome");
        auto& w=stats[width];
        double alpha=w.calls?0.25:1.0;
        auto time=std::max<int64_t>(1,elapsed_us);
        w.cost+=alpha*(time-w.cost);
        w.yield+=alpha*(emitted-w.yield);
        w.calls++;
        w.tokens+=emitted;
        w.us+=time;
        if(samples && samples%12==0) ++probe;
        ++samples;
    }
};

// DFlash produces a non-causal block. Choosing the verified prefix after
// the draft allows a narrow and a wide call to use the same proposal.
// Estimates are request-local and updated only through the first miss.
struct PrefixPolicy {
    struct Bin { double seen=0,hits=0; };
    std::array<std::array<Bin,4>,2> reliability{};
    int head_rows=0,shortened=0;
    static int budget(int remaining) {
        require(remaining>0,"invalid prefix budget");
        return remaining>=8?8:remaining>=4?4:remaining>=2?2:1;
    }
    static int bucket(int q) {
        require(q>=0 && q<=65535,"invalid draft confidence");
        return q/16384;
    }
    void learn(int position,int q,bool match) {
        auto& b=reliability[position>=3][bucket(q)];
        if(b.seen>=32) { b.hits*=0.5; b.seen*=0.5; }
        b.seen+=1;
        if(match) b.hits+=1;
    }
    int select(const WidthPolicy& policy,const int* confidence) const {
        // Conditional survival through draft j is required to emit j+1.
        // Calibrate the top-16 mass using a four-observation prior.
        double survival=1,expected=1,short_yield=1;
        for(int j=0;j<7;j++) {
            int q=confidence[j];
            auto& b=reliability[j>=3][bucket(q)];
            double prior=0.10+0.88*q/65535.0;
            survival*=(b.hits+4*prior)/(b.seen+4);
            expected+=survival;
            if(j==2) short_yield=expected;
        }
        // Use observed full-call times once both widths have samples.
        // A bounded ratio keeps a single page fault from locking a width.
        auto& wide=policy.stats[8];
        auto& narrow=policy.stats[4];
        double ratio=1.25;
        if(wide.calls>=2 && narrow.calls>=2)
            ratio=std::clamp(wide.cost/narrow.cost,1.05,1.6);
        return expected>=short_yield*ratio?8:4;
    }
};
}
