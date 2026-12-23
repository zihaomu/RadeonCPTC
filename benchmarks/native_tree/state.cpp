// CPU execution of the host/device slot functions used by the experimental HIP build.
#include "sched/advance_impl.h"
#include <array>
#include <algorithm>
#include <cassert>
#include <cstdio>
#include <cstdint>
#include <new>

using namespace rad;
struct Fixture {
    alignas(16) int32_t slab[256]{};
    StepSlot s{};
    AdvanceArgs a{};
    int32_t path[8]{};
    int32_t tok[7]{10,11,12,13,14,15,16}, choice[7]{41,42,43,44,45,46,0x524350};
    int32_t target[8]{};
    int base;
    Fixture(int start, bool fork, bool fused) : base(start) {
        a.slab = reinterpret_cast<char*>(slab);
        a.st=&s;
        s.ctx=start;
        s.tok[0]=8;
        a.n_seq=a.row_pitch=1;
        a.round=a.src_pitch=7;
        slab[0]=1;
        slab[3]=7;
        a.cu_off=4*4; a.sid_off=5*4; a.q_off=6*4;
        slab[6]=8;
        a.acc_off=7*4; a.tok_off=8*4; a.pos_off=16*4;
        a.parent_off=24*4; a.ctx_off=32*4;
        a.grp_off=128*4;
        a.n_groups=2;
        auto* g=new (a.slab+a.grp_off) AdvGroup[2]{};
        g[0].paged=1; g[0].block_size=4;
        g[0].pitch=16; g[0].slot_off=40*4;
        g[0].used_off=36*4; g[0].bt_off=64*4; g[0].first_off=38*4;
        g[1].slot_off=48*4; g[1].used_off=37*4; g[1].first_off=39*4;
        for (int i=0;i<16;++i) slab[64+i]=15-i;
        if (!fork) std::fill_n(choice,3,-1);
        if (fused) ++choice[6];
        a.src=tok; a.par=choice;
        a.mode=ADV_BTAKE; adv_row(a,0);
        assert(s.ntree==7 && s.par[29]==choice[6]);
        a.mode=ADV_TRUNK; adv_row(a,0);
        int first=(4-start%4)%4;
        for (int j=0;j<8;++j) {
            const bool side=first && fork && j>=first+4;
            const int logical=start+j-4*side;
            assert(slab[16+j]==logical);
            assert(slab[24+j]==j-1-(side && j==first+4?4:0));
            assert(slab[40+j]==physical(start+j));
            if (side) {
                assert((logical&3)!=3);
                assert(4*slab[64+logical/4+1]+logical%4==physical(start+j));
            }
        }
    }
    static int physical(int p) { return 4*(15-p/4)+p%4; }
    void verify(int leaf, int stop) {
        int n=0;
        for(int j=leaf;j>0;j=slab[24+j]) path[n++]=j;
        std::reverse(path,path+n);
        int prev=0;
        for(int i=0;i<n;++i) {
            target[prev]=slab[8+path[i]];
            prev=path[i];
        }
        target[prev]=77;
        const bool cut=stop<n; int32_t eos=cut ? slab[8+path[stop]] : 90;
        a.eog=&eos; a.n_eog=1;
        a.src=target;
        a.mode=ADV_ACCEPT; adv_row(a,0);
        n=std::min(n,stop);
        assert(s.acc==n && s.npath==n && s.n_acc==n+1 && s.ctx==base+n+1);
        assert(s.tok[0]==(cut ? eos:77));
        for(int i=0;i<n;++i) assert(s.path[i]==path[i]);
        // A unique sentinel per physical row detects stale/rejected sibling reads.
        std::array<uint32_t,64*65> page{};
        std::array<uint16_t,11*128> tail{};
        std::array<uint16_t,16*4> conv{};
        std::array<uint32_t,128*2> anchor{};
        for(int i=0;i<8;++i) {
            std::fill_n(&page[65*physical(base+i)],65,100+i);
            std::fill_n(&tail[((base+i)%11)*128],128,200+i);
            for(int ch=0;ch<4;++ch) conv[ch*16+8+i]=300+i;
            std::fill_n(&anchor[128+8*i],8,400+i);
        }
        auto copy=[&](void* p,int kind,int size) {
            AdvPool& pool=a.pool[0]; pool={};
            pool.grp=kind==ADV_POOL_PAGED?0:1;
            pool.kind=kind; pool.base=(char*)p; pool.n_layers=pool.n_head=1;
            pool.row_bytes=size; pool.n_ent=kind==3?11:16; pool.n_chan=kind==3?128:4;
            pool.copy_off=1; pool.rec_elems=8; pool.head_elems=pool.slot_elems=128;
            pool.hist=8;
            for(int tid=0;tid<64;++tid) adv_compact(a,0,0,0,0,tid,64);
        };
        copy(page.data(),ADV_POOL_PAGED,260);
        copy(tail.data(),3,2);
        copy(conv.data(),ADV_POOL_CONV,2);
        copy(anchor.data(),ADV_POOL_ANCHOR,4);
        for(int i=0;i<=n;++i) {
            int v=i==0 ? 0:path[i-1];
            for(int j=0;j<65;++j) assert(page[65*physical(base+i)+j]==unsigned(100+v));
            for(int j=0;j<128;++j) assert(tail[((base+i)%11)*128+j]==200+v);
            for(int j=0;j<4;++j) assert(conv[16*j+8+i]==300+v);
            for(int j=0;j<8;++j) assert(anchor[128+8*i+j]==unsigned(400+v));
        }
        a.mode=ADV_CTXTREE; adv_row(a,0);
        for(int j=1;j<8;++j) {
            int expected=-1;
            for(int i=0;i<n;++i) if(path[i]==j) expected=physical(base+i+1);
            assert(slab[40+j]==expected);
        }
    }
};
int main() {
    int cases=0;
    for(int ctx=1;ctx<=44;++ctx)
        for(int mode=0;mode<4;++mode)
            for(int leaf=0;leaf<8;++leaf)
                for(int stop=0;stop<8;++stop) {
                    Fixture f(ctx,mode&1,mode&2);
                    f.verify(leaf,stop);
                    ++cases;
                }
    printf("%d slot, branch, EOS, KV and state cases passed\n",cases);
}
