// Exercise the exact shared HIP/CPU slot update in a patched experimental tree.
#include <algorithm>
#include <cassert>
#include <cstdio>
#include "sched/advance_impl.h"

namespace {
struct Row {
    rad::AdvanceArgs args{};
    rad::StepSlot slot{};
    int32_t slab[48]{};
    int32_t payload[25]{10,11,12,13,14,15,16, 2,99,77,192,64};
    int32_t eos = 13;

    explicit Row(int pitch) {
        args.n_seq = args.row_pitch = 1;
        args.st = &slot;
        args.slab = reinterpret_cast<char*>(slab);
        args.sid_off = 4 * 4;
        args.cu_off = 5 * 4;
        args.q_off = 6 * 4;
        args.ctx_off = 7 * 4;
        args.tok_off = 8 * 4;
        args.src_pitch = pitch;
        args.eog = &eos;
        args.n_eog = 1;
        slab[0] = 1;
        slab[3] = 7;
        slab[6] = 8;
        slot.ctx = 50;
        payload[12] = pitch == 24 ? 0x435054 : 0x435055;
    }

    void propose() {
        args.src = payload;
        args.round = 7;
        args.mode = rad::ADV_BTAKE;
        rad::adv_row(args, 0);
        assert(slot.ntree == 0);
    }

    void verify(int n, int target) {
        int32_t y[8]{};
        std::copy_n(slot.tok, 8, slab + 8);
        std::copy_n(slot.tok + 1, n, y);
        y[n] = target;
        slab[7] = slot.ctx;
        args.mode = rad::ADV_ACCEPT;
        args.src = y;
        rad::adv_row(args, 0);
        args.src = nullptr;
    }
};
}

int main() {
    for (int pitch : {24, 25}) {
        for (int test = 0; test < 10; ++test) {
            Row r(pitch);
            auto& s = r.slot;
            if (test == 1) r.payload[7] = 0;    // rejection of the very first draft
            if (test == 7) r.payload[10] = 128; // equal to threshold, no override
            r.propose();
            assert(s.tok[1] == 10 && s.par[28]);
            if (test == 2) r.slab[0] = 0;       // slot reused by host
            if (test == 3) r.slab[3] = 2;       // shortened verify
            if (test == 9) {
                r.verify(7, 88);                // EOS inside an otherwise matching chain
                assert(s.acc == 3 && s.tok[0] == r.eos && s.n_acc == 4);
                continue;
            }
            r.verify(test == 1 ? 0 : test == 4 ? 1 : 2, test == 5 ? 98 : 99);
            if (test == 6) ++s.ctx;             // stale history
            if (test == 8) r.payload[12] ^= 1;  // wrong kernel marker
            r.slab[0] = 1;
            const int committed = s.ctx;
            r.propose();
            const bool changed = test < 2;
            assert(s.par[27] == changed && s.par[28] == (test != 8));
            assert(s.ctx == committed && s.tok[1] == (changed ? 77 : 10));
            if (changed) {
                assert(!s.par[20]);
                r.verify(0, 55); // the target can still reject the promoted child
                assert(s.ctx == committed + 1 && s.acc == 0 && s.tok[0] == 55);
            }
        }
    }
    std::puts("20 slot cases passed");
}
