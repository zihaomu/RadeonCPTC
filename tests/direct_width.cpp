// SPDX-License-Identifier: Apache-2.0
#include "../src/direct/width.hpp"
using direct::WidthPolicy;
using direct::require;

int main() {
    for(int cap:{2,3,4,8}) {
        WidthPolicy policy;
        for(int rem=128;rem>0;--rem) {
            int w=policy.choose(cap,rem);
            require(w<=cap && w<=rem && (w==1 || w==cap || w==(cap==8?4:2)),"unsafe tail");
            policy.observe(w,1,1000*w);
        }
        require(policy.stats[1].calls>100,"reject expensive drafts");
    }
    WidthPolicy policy;
    for(int i=0;i<96;i++) {
        int w=policy.choose(8,64);
        policy.observe(w,w,w==8?4000:3000);
    }
    require(policy.stats[8].calls>80,"prefer productive wide window");
    int old=policy.stats[4].calls;
    for(int i=0;i<180;i++) {
        int w=policy.choose(8,64);
        policy.observe(w,w==4?4:1,w==8?6000:2200);
    }
    require(policy.stats[4].calls-old>120,"adapt to changed acceptance");
    require(policy.choose(8,1)==1,"one remaining token");
    require(WidthPolicy{}.choose(8,7)==4,"calibrate a shorter window");
    require(WidthPolicy{}.choose(8,8)==8,"independent request");
}
