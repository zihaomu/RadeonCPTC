// SPDX-License-Identifier: Apache-2.0
#include "../src/direct/width.hpp"
using direct::WidthPolicy;
using direct::require;

int main() {
    int hints[7];
    using direct::continuation;
    require(continuation({},hints,7)==0 && hints[0]==-1,"empty history");
    require(continuation({1,2,3,4,5,1,2,3},hints,2)==2 &&
            hints[0]==4 && hints[1]==5,"committed continuation");
    require(continuation({1,2,3,4,5,1,2,3,4,6,1,2,3},hints,7)==1 &&
            hints[0]==4 && hints[1]==-1,"ambiguous suffix");
    require(continuation({1,2,3,248046,1,2,3},hints,7)==0,"chat boundary");
    require(continuation({1,2,3,4,5,1,2,3,4,6,1,2,3,4},hints,7)==0,"conflicting hints");
    require(continuation({1,2,3,4,5,2,3,4,6,1,2,3,4},hints,1)==1 &&
            hints[0]==5,"prefer longer suffix");
    std::vector<int> far{1,2,3,4};
    far.resize(1048560,5);
    far.insert(far.end(),{1,2,3});
    require(continuation(far,hints,7)==0 && hints[6]==-1,"bounded lookup");
    for(int cap:{2,3,4,8}) {
        WidthPolicy policy;
        for(int rem=128;rem>0;--rem) {
            int w=policy.choose(cap,rem);
            require(w<=cap && w<=rem && (w==1 || w==cap || w==(cap==8?4:2)),"unsafe tail");
            policy.observe(w,1,1000*w);
        }
        require(policy.stats[1].calls>100,"reject expensive drafts");
    }
    direct::PrefixPolicy prefix;
    WidthPolicy fresh;
    for(int r=1;r<=32;r++) {
        int n=prefix.budget(r);
        require(n<=r && (n==8 || n==4 || n==2 || n==1),"unsafe prefix tail");
    }
    int high[7]={65000,65000,65000,65000,65000,65000,65000};
    int weak[7]={5000,65000,65000,32000,25000,4000,8000};
    require(prefix.select(fresh,high)==8 && prefix.select(fresh,weak)==4,"untrained prefix width");
    for(int n=0;n<40;n++) prefix.learn(0,high[0],false);
    require(prefix.select(fresh,high)==4,"learn early mismatch");
    require(!prefix.reliability[1][3].seen,"unverified suffix must not be scored");
    require(direct::PrefixPolicy{}.select(fresh,high)==8,"cross-request prefix leak");
    for(int n=0;n<80;n++) prefix.learn(0,high[0],true);
    require(prefix.select(fresh,high)==8,"recover from rejections");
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
