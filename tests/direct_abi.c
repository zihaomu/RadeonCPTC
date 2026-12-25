// SPDX-License-Identifier: Apache-2.0
#include "radeoncptc/direct.h"
#include <stdio.h>
#define EXPECT(x) do { if(!(x)) { fprintf(stderr,"line %d: %s: %s\n",__LINE__,#x,rc_direct_error());return 1; } } while(0)

int main(int argc, char** argv) {
    rcptc_engine* e=NULL;
    rc_config c={0,sizeof(c),512,256,2,1,0,0,1,0};
    EXPECT(rc_direct_open("missing",&c,&e)==RC_INVALID && !e);
    c.abi=RC_ABI;
    EXPECT(rc_direct_state_bytes(RC_DIRECT_MAX_CONTEXT)>UINT32_MAX);
    EXPECT(!rc_direct_state_bytes(RC_DIRECT_MAX_CONTEXT+1));
    c.context=RC_DIRECT_MAX_CONTEXT+1;
    EXPECT(rc_direct_open("missing",&c,&e)==RC_INVALID && !e);
    c.context=512;
    c.mtp=1;
    EXPECT(rc_direct_open("missing",&c,&e)==RC_INVALID && !e);
    EXPECT(rc_direct_open_dflash2("missing",&c,NULL,&e)==RC_INVALID && !e);
    EXPECT(rc_direct_open_dflash2("missing",&c,"pack",&e)==RC_INVALID && !e);
    c.slots=1;
    EXPECT(rc_direct_open_dflash2("missing",&c,"pack",&e)==RC_INVALID && !e);
    c.slots=2;
    if(argc==1) return 0;
    c.mtp=0;
    EXPECT(rc_direct_open(argv[1],&c,&e)==RC_OK);
    uint32_t ids[513]={248320};
    uint64_t h=0,other=0;
    rc_capacity before,after;
    EXPECT(rc_direct_capacity(e,&before)==RC_OK);
    EXPECT(rc_direct_admit(e,ids,1,1,&h)==RC_INVALID);
    ids[0]=1;
    EXPECT(rc_direct_admit(e,ids,513,1,&h)==RC_INVALID);
    EXPECT(rc_direct_admit(e,ids,257,1,&h)==RC_OK);
    EXPECT(rc_direct_admit(e,ids,1,1,&other)==RC_FULL);
    rc_work w={h,0,256};
    rc_result r;
    EXPECT(rc_direct_step(e,&w,1,&r,0)==RC_INVALID);
    EXPECT(rc_direct_step(e,&w,1,&r,1)==RC_OK && r.count==0 && r.position==256);
    EXPECT(rc_direct_step(e,&w,1,&r,1)==RC_INVALID);
    w.position=256;
    EXPECT(rc_direct_step(e,&w,1,&r,1)==RC_OK && r.done && r.count==1);
    EXPECT(rc_direct_retire(e,h)==RC_OK);
    EXPECT(rc_direct_admit(e,ids,256,1,&other)==RC_OK && other!=h);
    EXPECT(rc_direct_retire(e,h)==RC_INVALID);
    EXPECT(rc_direct_retire(e,other)==RC_OK);
    EXPECT(rc_direct_admit(e,ids,1,2,&h)==RC_OK);
    EXPECT(rc_direct_admit(e,ids,1,2,&other)==RC_OK);
    rc_work pair[2]={{h,0,1},{other,0,1}};
    rc_result results[2];
    EXPECT(rc_direct_step(e,pair,2,results,2)==RC_INVALID);
    EXPECT(rc_direct_step(e,&pair[0],1,&r,1)==RC_OK && !r.done);
    EXPECT(rc_direct_step(e,&pair[1],1,&r,1)==RC_OK && !r.done);
    pair[0].position=pair[1].position=1;
    pair[1].handle=h;
    EXPECT(rc_direct_step(e,pair,2,results,2)==RC_INVALID);
    pair[1].handle=other;
    EXPECT(rc_direct_step(e,pair,2,results,2)==RC_OK);
    EXPECT(results[0].done && results[1].done && results[0].ids[0]==results[1].ids[0]);
    EXPECT(rc_direct_retire(e,h)==RC_OK && rc_direct_retire(e,other)==RC_OK);
    EXPECT(rc_direct_drain(e)==RC_OK);
    EXPECT(rc_direct_capacity(e,&after)==RC_OK && before.free_pages==after.free_pages &&
           before.free_slots==after.free_slots);
    rc_direct_close(e);
    return 0;
}
