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
}
