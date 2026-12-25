// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "wave32.cuh"

namespace rcptc_device {
constexpr int8_t values[64] = {
-127,-109,-98,-90,-84,-78,-74,-69,-65,-61,-58,-55,-51,-48,-45,-43,-40,-37,-34,-32,-29,-27,-24,-21,-19,-16,-14,-11,-8,-6,-3,0,3,6,8,11,14,16,19,21,24,27,29,32,34,37,40,43,45,48,51,55,58,61,65,69,74,78,84,90,98,109,127,0
};


constexpr unsigned book_word(unsigned n) {
    return uint8_t(values[n]) | unsigned(uint8_t(values[n+1])) << 8 |
           unsigned(uint8_t(values[n+2])) << 16 | unsigned(uint8_t(values[n+3])) << 24;
}
// Two disjoint 16-bit states (q and q+4) share one 32-bit window. Work
// modulo 2^16 independently in each half, including the logical shifts.
using U16x2 = unsigned short __attribute__((ext_vector_type(2)));
__device__ __forceinline__ U16x2 indices(unsigned x) {
    const U16x2 state = __builtin_bit_cast(U16x2,x);
    return ((state * 0x9282u) >> 11) + ((state * 0xa981u) >> 11);
}
__device__ __forceinline__ unsigned merge(unsigned x, unsigned y, unsigned z, unsigned t) {
    return pack4(pack2(x,y),pack2(z,t));
}

// Four independent byte lookups. Select one byte from each group of 8,
// then use the three high bits of each index to reduce the selection tree.
__device__ __forceinline__ unsigned reg4(unsigned indices) {
    unsigned leaf[8], pair[4];
    const unsigned sel = indices & 0x07070707u;
#pragma unroll
    for (unsigned t=0; t<8; ++t)
        leaf[t] = __builtin_amdgcn_perm(book_word(8*t+4),book_word(8*t),sel);
    const unsigned s0 = ((indices >> 1) & 0x04040404u) | 0x03020100u;
    const unsigned s1 = ((indices >> 2) & 0x04040404u) | 0x03020100u;
    const unsigned s2 = ((indices >> 3) & 0x04040404u) | 0x03020100u;
#pragma unroll
    for (unsigned t=0; t<4; ++t)
        pair[t] = __builtin_amdgcn_perm(leaf[2*t+1],leaf[2*t],s0);
    const unsigned lo = __builtin_amdgcn_perm(pair[1],pair[0],s1);
    const unsigned hi = __builtin_amdgcn_perm(pair[3],pair[2],s1);
    return __builtin_amdgcn_perm(hi,lo,s2);
}
}
