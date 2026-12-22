// RadeonCPTC integration with the Radiance launch and AQL APIs.
// Qwen4 TP2 expert Down, CPTC16Q5, gfx1201. Each wave owns 16 output
// columns, both 128-K units, and the complete run of one map entry.
#include "r4d.h"
#include "r4d_args.h"
#include "r4d_chain.h"
#include "r4d_cptc_args.h"
#include "r4d_emit.h"
#include "r4d_fp8_wmma.h"
#include "r4d_iqr_dec.h"
#include <cstdlib>
#include <cstring>

namespace r4d_cptc {
using namespace r4d_fp8;
using namespace r4d_iqr_dev;
using Word4 = r4d_iqr_u4v;
using Global4 = r4d_iqr_gu4;
using GlobalScale = r4d_iqr_gf32;
using GlobalWord = r4d_iqr_gu32;
#include "cptc4.inl"

// The AQL recorder recognizes the chain by the r4dchain template name.
// Every block must enter and leave it exactly once, including dropped slots.
template<unsigned NT, unsigned NW, bool Reg, bool Map, class Chain>
__global__ __launch_bounds__(NW*32) R4D_WAVES(NT>4 ? 6 : 8)
void down(Launch g) {
    if (Chain::on) r4d_chain_wait();
    run<NT,NW,Reg,Map>(g);
    if (Chain::on) r4d_chain_done();
}

template<bool Reg>
int dispatch(const Launch& g, RadStream stream) {
    constexpr unsigned nw=8;
    const dim3 grid(128/nw,g.gx);
#define CALL(nt, map, chain) R4D_EMIT(stream, (down<nt,nw,Reg,map,chain>),grid,dim3(nw*32),0,g)
    if (g.packed) return CALL(8,true,R4dUnchained);
    if (g.map && !g.dec_map) return CALL(4,true,R4dUnchained);
    if (g.map) return g.chain ? CALL(1,true,r4dchain) : CALL(1,true,R4dUnchained);
    return g.chain ? CALL(1,false,r4dchain) : CALL(1,false,R4dUnchained);
#undef CALL
}
int launch(const Launch& g, RadStream stream) {
    static const bool reg = std::getenv("CPTC_RDNA_REG") != nullptr;
    return reg ? dispatch<true>(g,stream) : dispatch<false>(g,stream);
}
} // namespace r4d_cptc
