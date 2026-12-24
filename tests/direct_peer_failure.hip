// SPDX-License-Identifier: Apache-2.0
#include "radeoncptc/direct.h"
#include <cstdio>
#include <cstring>
#include <memory>

int main(int argc,char** argv) {
    if(argc!=2) return 2;
    rc_config config{RC_ABI,sizeof(rc_config),8192,512,1,2,0,0,1,0};
    rcptc_engine* e=nullptr;
    if(rc_direct_open(argv[1],&config,&e)!=RC_OK) {
        std::fprintf(stderr,"open: %s\n",rc_direct_error());
        return 1;
    }
    std::unique_ptr<rcptc_engine,decltype(&rc_direct_close)> cleanup(e,rc_direct_close);
    uint32_t ids[]={248045,3,4,5};
    uint64_t h=0;
    if(rc_direct_admit(e,ids,4,2,&h)!=RC_OK) return 1;
    rc_result output{};
    rc_work work{h,0,4};
    if(rc_direct_step(e,&work,1,&output,1)!=RC_FATAL ||
        !std::strstr(rc_direct_error(),"lost rank-1") || output.count || output.position) return 1;
    if(rc_direct_step(e,&work,1,&output,1)!=RC_FATAL || rc_direct_retire(e,h)!=RC_FATAL) return 1;
    std::puts("Lost TP2 completion isolated before batch publication");
}
