// SPDX-License-Identifier: Apache-2.0
#include "../src/direct/width.hpp"
#include "../src/direct/kernel_registry.hpp"
using direct::WidthPolicy;
using direct::require;

int main() {
    using namespace direct;
    for(int n:{4,6,8}) for(int rem=1;rem<=128;rem++) {
        int width=PrefixPolicy::fixed_budget(n,rem);
        require(width<=rem && width<=n && (width==n || (rem<n && (width==1 || width==2 || width==4))),
                "invalid fixed-width tail");
    }
    WidthPolicy learned;
    for(int i=0;i<128;i++) {
        int width=learned.choose(8,64,true);
        learned.observe(width,width==6?5:1,1000);
    }
    require(learned.stats[6].calls>100 && learned.stats[4].calls && learned.stats[8].calls,
            "six-row throughput selection");
    static_assert(KernelRegistry::input_reserve(512)==(8u<<20));
    static_assert(KernelRegistry::input_reserve(4096)>=4096u*4100);
    KernelRegistry reg;
    require(!reg.gu(true,8) && !reg.registers(true,8,true) && !reg.pair(512,8192),"default opt-in");
    reg.automatic=true;
    require(reg.gu(true,8) && !reg.gu(false,8) && !reg.registers(true,6,true) &&
            reg.registers(true,8,true) && !reg.registers(true,8,false) &&
            !reg.registers(false,8,true) && reg.pair(512,8192) && !reg.pair(1,8192) &&
            reg.pack_hc(32,false) && reg.pack_hc(6,true),"shape guards");
    require(!reg.trial(8,false,false) && reg.trial(8,true,false) && reg.trial(6,false,true),
            "skip identical verifier graph variants");
    reg.rules[0].mode=KernelRegistry::Mode::on;
    reg.rules[1].mode=KernelRegistry::Mode::off;
    {
        KernelScope other(reg,false);
        require(!reg.pair(512,8192) && reg.gu(true,1) && !reg.gu(false,1),"explicit kernel overrides");
    }
    require(reg.automatic && !reg.registers(true,8,true) && !reg.trial(8,true,false),"restore dispatch");
    require(reg.piece(2048,true,true)==512 && reg.piece(1024,true,false)==1024,"staging policy");
    for(int span:{128,256,512,1024}) {
        reg.trunk=KernelRegistry::parse_trunk(std::to_string(span));
        for(int n:{1,127,129,511,1024,2049,4096}) {
            int part=reg.piece(n,true,false);
            require(part==std::min(n,span) && reg.piece(n,false,true)==n,"trunk shape");
            int visited=0;
            for(int i=0;i<n;i+=part) {
                int end=std::min(i+part,n);
                require(i==visited && end-i<=span && end>i,"non-contiguous causal pieces");
                visited=end;
            }
            require(visited==n,"incomplete prompt");
        }
    }
    bool rejected=false;
    try {KernelRegistry::parse_trunk("128garbage");} catch(const std::invalid_argument&) {rejected=true;}
    require(rejected,"invalid trunk shape");
    KernelTrial trial;
    trial.observe(false,-1);
    require(!trial.variants[0].calls,"invalid timing sample");
    for(int i=0;i<80;i++) {
        bool arm=trial.select();
        trial.observe(arm,arm?900:1800);
    }
    require(trial.variants[1].calls>65 && trial.variants[0].calls>2,"select fast kernels and reprobe");
    for(int i=0;i<160;i++) {
        bool arm=trial.select();
        trial.observe(arm,arm?2100:800);
    }
    require(trial.variants[0].calls>130 && !KernelTrial{}.select(),"recover from latency reversal");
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
