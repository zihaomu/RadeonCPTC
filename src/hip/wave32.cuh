// SPDX-License-Identifier: Apache-2.0
// Wave reductions and fragment mapping adapted from Radiance r4d_common.h,
// r4d_iqr_dec.h and r4d_fp8_wmma.h. See NOTICE and THIRD_PARTY.md.
#pragma once
#include <hip/hip_runtime.h>
#include <cstdint>

namespace rcptc_device {
using Word4 = unsigned __attribute__((ext_vector_type(4)));
using Global4 = const Word4 __attribute__((address_space(1)))*;
using GlobalScale = const float __attribute__((address_space(1)))*;
using GlobalWord = const unsigned __attribute__((address_space(1)))*;
using i2v = int __attribute__((ext_vector_type(2)));
using f8v = float __attribute__((ext_vector_type(8)));
using i8v = int __attribute__((ext_vector_type(8)));
constexpr unsigned kTrPitch=136, kTrBytes=16*kTrPitch;
#define RC_DEV __device__ __forceinline__

RC_DEV uint16_t f32_to_bf16(float x) {
    auto u=__float_as_uint(x);
    return uint16_t((u+0x7fff+((u>>16)&1))>>16);
}
RC_DEV uint32_t bf16x2_rne(float a,float b) {
    return f32_to_bf16(a) | (uint32_t(f32_to_bf16(b))<<16);
}
RC_DEV unsigned pack2(unsigned x,unsigned y) {return __builtin_amdgcn_perm(y,x,0x0c0c0400);}
RC_DEV unsigned pack4(unsigned x,unsigned y) {return __builtin_amdgcn_perm(y,x,0x05040100);}
RC_DEV unsigned frag_c(unsigned l) {return l&15;}
RC_DEV unsigned frag_k0(unsigned l) {return (l>>4)*8;}
RC_DEV unsigned acc_row(unsigned l,unsigned j) {return frag_k0(l)+j;}
RC_DEV f8v mma_i8(i2v a,i2v b,f8v c) {
    return __builtin_bit_cast(f8v,__builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(
        true,a,true,b,__builtin_bit_cast(i8v,c),false));
}
RC_DEV float swap16(float x) {
    auto u=__float_as_int(x);
    return __int_as_float(__builtin_amdgcn_permlanex16(u,u,0x76543210,0xfedcba98,false,false));
}
struct Stage8 {i2v parts[4];};
RC_DEV i2v frag_of(const Stage8& x,unsigned i) {return x.parts[i];}
RC_DEV void wave_fence() {
    __builtin_amdgcn_fence(__ATOMIC_RELEASE,"wavefront","local");
    __builtin_amdgcn_wave_barrier();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE,"wavefront","local");
}
RC_DEV void frag(const unsigned (&w)[16],uint8_t* tr,unsigned lane,Stage8 (&s)[2]) {
#pragma unroll
    for (unsigned r=0;r<16;++r) *(unsigned*)(tr+r*kTrPitch+lane*4)=w[r];
    wave_fence();
    auto row=tr+frag_c(lane)*kTrPitch+frag_k0(lane);
#pragma unroll
    for (unsigned i=0;i<8;++i) s[i/4].parts[i%4]=*(const i2v*)(row+i*16);
    wave_fence();
}
#undef RC_DEV
template <int CTRL>
__device__ __forceinline__ float r4d_dpp_xor_add(float v) {
    return v + __builtin_bit_cast(float,
        __builtin_amdgcn_update_dpp(0, __builtin_bit_cast(int, v), CTRL, 0xF, 0xF, true));
}
__device__ __forceinline__ float r4d_pick(bool c, float x, float y) { return c ? x : y; }
__device__ __forceinline__ float red16(float (&a)[16], uint32_t lane) {
    const bool l1 = lane & 1u, l2 = lane & 2u, l4 = lane & 4u, l8 = lane & 8u;
    float b[8], c[4], d[2];
#pragma unroll
    for (uint32_t q = 0; q < 16; ++q) a[q] = r4d_dpp_xor_add<0x161>(a[q]);
#pragma unroll
    for (uint32_t j = 0; j < 8; ++j) b[j] = r4d_dpp_xor_add<0x162>(r4d_pick(l1, a[8 + j], a[j]));
#pragma unroll
    for (uint32_t j = 0; j < 4; ++j) c[j] = r4d_dpp_xor_add<0x164>(r4d_pick(l2, b[4 + j], b[j]));
#pragma unroll
    for (uint32_t j = 0; j < 2; ++j) d[j] = r4d_dpp_xor_add<0x168>(r4d_pick(l4, c[2 + j], c[j]));
    const float v = r4d_pick(l8, d[1], d[0]);
    return v + swap16(v);
}
__device__ __forceinline__ uint32_t red16_row(uint32_t lane) {
    return (lane & 1u) << 3 | (lane & 2u) << 1 | (lane & 4u) >> 1 | (lane & 8u) >> 3;
}
} // namespace rcptc_device
