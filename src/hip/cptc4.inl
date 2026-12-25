// SPDX-License-Identifier: Apache-2.0
// RadeonCPTC wave32 core. Included inside the backend namespace with its
// Launch descriptor and fragment primitives. A wave owns 16 columns.
// The previous tile wraps within the 128-row tail-biting unit.
constexpr int bias = 0x4b400000;
constexpr float bias_f = 12582912.f;
__device__ __constant__ unsigned table[16] = {
    book_word(0),book_word(4),book_word(8),book_word(12),
    book_word(16),book_word(20),book_word(24),book_word(28),
    book_word(32),book_word(36),book_word(40),book_word(44),
    book_word(48),book_word(52),book_word(56),book_word(60)
};

#define CPTC_DEV __device__ __forceinline__
struct Raw { Word4 a,b,c; };
CPTC_DEV Raw read_tile(Global4 w, unsigned rt, unsigned kb, unsigned lane) {
    const unsigned prev = (rt & ~7u) | ((rt-1) & 7u);
    const unsigned i = (rt*2+kb)*64 + lane;
    return {w[i], w[i+32], w[(prev*2+kb)*64+lane]};
}

template<bool Reg>
CPTC_DEV void decode(const Raw& src, const uint8_t* book, unsigned (&out)[16]) {
#pragma unroll
    for (unsigned half=0; half<2; ++half) {
        const auto a = half ? src.b : src.a;
        const auto b = half ? src.c : src.b;
        unsigned v[8][4];
#pragma unroll
        for (unsigned e=0; e<4; ++e) {
#pragma unroll
            for (unsigned q=0; q<4; ++q) {
                const unsigned pair = q ? __builtin_amdgcn_alignbit(a[e],b[e],32-4*q) : a[e];
                const U16x2 k = indices(pair);
                v[q][e] = Reg ? k[1] : book[k[1]];
                v[q+4][e] = Reg ? k[0] : book[k[0]];
            }
        }
#pragma unroll
        for (unsigned q=0; q<8; ++q) {
            unsigned x = merge(v[q][0],v[q][1],v[q][2],v[q][3]);
            out[15-8*half-q] = Reg ? reg4(x) : x;
        }
    }
}

struct Early {
    unsigned x[2][2];
    float fx[2][2], part[2], row_scale;
};
template<unsigned NR, bool Reg>
CPTC_DEV void dot(const Launch& g, unsigned row, unsigned rt, unsigned lane,
                  const unsigned (&weights)[2][16], const Early& early) {
    float acc[NR][16] = {}, scale[NR] = {};
#pragma unroll
    for (unsigned kb=0; kb<2; ++kb) {
        const auto& w = weights[kb];
#pragma unroll
        for (unsigned m=0; m<NR; ++m) {
            const unsigned x = early.x[m][kb];
            const float f = early.fx[m][kb] * early.part[kb];
            scale[m] += f;
#pragma unroll
            for (unsigned r=0; r<16; ++r) {
                const int d = __builtin_amdgcn_sudot4(true,int(w[r]),true,int(x),bias,false);
                acc[m][r] = __builtin_fmaf(__int_as_float(d), f, acc[m][r]);
            }
        }
    }
    float sum[NR];
#pragma unroll
    for (unsigned m=0; m<NR; ++m) {
#pragma unroll
        for (unsigned r=0; r<16; ++r)
            acc[m][r] = __builtin_fmaf(-bias_f,scale[m],acc[m][r]);
        sum[m] = red16(acc[m],lane);
    }
    const unsigned col = rt*16 + red16_row(lane);
    const float v = NR==2 && lane>=16 ? sum[NR-1] : sum[0];
    if (lane < NR*16) g.y[size_t(row+(lane>>4))*g.y_ld+col] = f32_to_bf16(v*early.row_scale);
}

template<unsigned NT, bool Reg>
CPTC_DEV void tiled(const Launch& g, unsigned row, unsigned count, unsigned rt, unsigned lane,
                    const unsigned (&weights)[2][16], GlobalScale s, uint8_t* tr) {
    const unsigned col0 = rt*16 + acc_row(lane,0);
    const unsigned tok = frag_c(lane);
    // Decode K once and keep both halves in fragment order. Only a single
    // token tile is live during the multiply, even for a 128-row packed run.
    Stage8 block[2][2];
#pragma unroll
    for (unsigned kb=0; kb<2; ++kb) {
        const auto& w = weights[kb];
        frag(w,tr,lane,block[kb]);
    }
#pragma unroll 1
    for (unsigned j=0; j<NT && j*16<count; ++j) {
        const unsigned m = row + min(j*16+tok,count-1);
        const int8_t* xp = g.x + size_t(m)*g.x_ld + frag_k0(lane);
        f8v acc = {};
        float corr = 0;
#pragma unroll
        for (unsigned kb=0; kb<2; ++kb) {
            const float f = s[2048+kb] * g.xs[size_t(m)*g.xs_ld+kb];
            f8v raw = __builtin_bit_cast(f8v,(i8v)(bias));
#pragma unroll
            for (unsigned k=0; k<8; ++k) {
                const uint2 v = *(const uint2*)(xp+kb*128+k*16);
                i2v b = {int(v.x),int(v.y)};
                raw = mma_i8(frag_of(block[kb][k/4], k%4),b,raw);
            }
            corr += f;
#pragma unroll
            for (unsigned t=0; t<8; ++t)
                acc[t] = __builtin_fmaf(raw[t], f, acc[t]);
        }
        if (j*16+tok < count) {
            float v[8];
#pragma unroll
            for (unsigned t=0; t<8; ++t)
                v[t] = __builtin_fmaf(-bias_f,corr,acc[t])*s[col0+t];
            *(uint4*)(g.y+size_t(m)*g.y_ld+col0) =
                make_uint4(bf16x2_rne(v[0],v[1]),bf16x2_rne(v[2],v[3]),
                           bf16x2_rne(v[4],v[5]),bf16x2_rne(v[6],v[7]));
        }
    }
}

template<unsigned NT, unsigned NW, bool Reg, bool Map>
CPTC_DEV void run(const Launch& g) {
    constexpr bool packed = NT == 8;
    constexpr bool can_dot = NT == 1;
    constexpr unsigned cols = NW*16;
    const unsigned tid=threadIdx.x, lane=tid&31, wave=tid>>5;
    __shared__ __attribute__((aligned(16))) uint8_t tr[NW*kTrBytes];
    __shared__ unsigned lut[16], sel[4];
    const unsigned slot = blockIdx.y, c0=blockIdx.x*cols;
    const auto zero = [&](unsigned a, unsigned b) {
        for (unsigned i=tid; i < (b-a)*cols; i+=NW*32)
            g.y[size_t(a+i/cols)*g.y_ld+c0+i%cols]=0;
    };
    unsigned e,row,end;
    if constexpr (!Reg) {
        if (tid < 16) lut[tid]=table[tid];
    }
    if constexpr (Map) {
        if (slot >= g.map[0]) return;
        e = g.map[2*slot+1];
        row = g.map[2*slot+2];
        if (e == 0xffffffffu) {
            zero(row,min(g.T,row+16*NT));
            return;
        }
        if constexpr (packed) {
            end = row + (e >> 16);
            e &= 65535;
        } else end = min(unsigned(g.off[e+1]),min(g.T,row+16*NT));
    } else {
        // One block per sorted slot. Exactly one expert contains a live
        // slot. Its first row owns the run, cut at the same 16-row boundary
        // as the reference so dot vs WMMA and rounding remain unchanged.
        const unsigned live = g.off[g.n_expert];
        if (slot >= live) {
            zero(slot,slot+1);
            return;
        }
        static_assert(NW==8);
        const unsigned a = tid < g.n_expert ? g.off[tid] : live;
        const unsigned b = tid+1 < g.n_expert ? g.off[tid+1] : live;
        if (a <= slot && slot < b) {
            sel[0] = tid;
            sel[1] = a;
            sel[2] = b;
        }
        __syncthreads();
        if ((slot&15) && sel[1]!=slot) return;
        e = sel[0]; row = slot; end = min(sel[2],(slot|15u)+1);
    }
    if constexpr (!Reg && Map) __syncthreads();
    const uint8_t* book=(const uint8_t*)lut;
    e = __builtin_amdgcn_readfirstlane(e);
    row = __builtin_amdgcn_readfirstlane(row);
    const unsigned count = __builtin_amdgcn_readfirstlane(end)-row;
    const unsigned rt = c0/16 + wave;
    const auto cls = (e&1) ? g.c[1] : g.c[0];
    using Table = const void* const __attribute__((address_space(1)))*;
    auto uniform_base = [&](const void* ptr) {
        auto p = uint64_t(ptr);
        auto lo = uint32_t(__builtin_amdgcn_readfirstlane(unsigned(p)));
        auto hi = uint32_t(__builtin_amdgcn_readfirstlane(unsigned(p >> 32)));
        return uint64_t(hi) << 32 | lo;
    };
    const auto w = (Global4)uniform_base(((Table)cls.w)[e/2]);
    const auto s = (GlobalScale)uniform_base(((Table)cls.s)[e/2]);
    Raw data[2] = {read_tile(w,rt,0,lane),read_tile(w,rt,1,lane)};
    Early early;
    if constexpr (can_dot) {
#pragma unroll
        for (unsigned kb = 0; kb < 2; ++kb) {
#pragma unroll
            for (unsigned m=0; m<2; ++m) {
                const unsigned t = row + (m < count ? m : 0);
                early.x[m][kb] = *(GlobalWord)(g.x+size_t(t)*g.x_ld+128*kb+4*lane);
                early.fx[m][kb] = g.xs[size_t(t)*g.xs_ld+kb];
            }
            early.part[kb] = s[2048+kb];
        }
        early.row_scale=s[rt*16+red16_row(lane)];
    }
    unsigned weights[2][16];
#pragma unroll
    for (unsigned kb=0;kb<2;++kb) decode<Reg>(data[kb],book,weights[kb]);
    if constexpr (can_dot) {
        if (count==1) return dot<1,Reg>(g,row,rt,lane,weights,early);
        if (count==2) return dot<2,Reg>(g,row,rt,lane,weights,early);
    }
    tiled<NT,Reg>(g,row,count,rt,lane,weights,s,tr+wave*kTrBytes);
}
#undef CPTC_DEV

// TP1 Down and TP1/TP2 Gate+Up. One workgroup per first live row in a
// 16-row expert run. No host histogram or fixed routing assumptions.
template<bool Uniform=false,class Args>
__device__ __forceinline__ void projection(const Args& g, unsigned slot) {
    const unsigned tid=threadIdx.x, lane=tid&31, wave=tid>>5;
    const unsigned rt=blockIdx.x*4+wave, kb_count=g.x_ld/128;
    __shared__ __attribute__((aligned(16))) uint8_t tr[4*kTrBytes];
    __shared__ unsigned lut[16];
    if (slot>=g.T) return;
    if (slot>=unsigned(g.off[g.n_expert])) {
        if (lane<16) g.y[size_t(slot)*g.y_ld+rt*16+lane]=0;
        return;
    }
    unsigned e=0, hi=g.n_expert;
    while (e+1<hi) {
        unsigned mid=(e+hi)/2;
        if (unsigned(g.off[mid])<=slot) e=mid;
        else hi=mid;
    }
    if ((slot-g.off[e])%16) return;
    const unsigned count=min(16u,unsigned(g.off[e+1])-slot);
    if (tid<16) lut[tid]=table[tid];
    __syncthreads();
    const auto book=(const uint8_t*)lut;
    const auto w=(Global4)g.c[e&1].w[e/2];
    const auto s=(GlobalScale)g.c[e&1].s[e/2];
    const auto input=[&](unsigned t) {
        if (!g.sorted) return t;
        const int f=g.sorted[t];
        return f<0 ? 0u : (g.inv_k ? __umulhi(unsigned(f),g.inv_k) : unsigned(f));
    };
    const unsigned prev=(rt&~7u)|((rt-1)&7u);
    const auto unpack=[&](unsigned kb, unsigned (&codes)[16]) {
        unsigned i=(rt*kb_count+kb)*64+lane;
        decode<false>({w[i],w[i+32],w[(prev*kb_count+kb)*64+lane]},book,codes);
    };
    if (!Uniform && count==1) {
        const unsigned m=input(slot);
        float acc[16]={};
#pragma unroll 1
        for (unsigned kb=0;kb<kb_count;++kb) {
            unsigned codes[16];
            unpack(kb,codes);
            unsigned x=*(GlobalWord)(g.x+size_t(m)*g.x_ld+kb*128+4*lane);
            const float scale=s[g.y_ld+kb]*g.xs[size_t(m)*g.xs_ld+kb];
#pragma unroll
            for (unsigned r=0;r<16;++r)
                acc[r]+=float(__builtin_amdgcn_sudot4(true,int(codes[r]),true,int(x),0,false))*scale;
        }
        unsigned col=rt*16+red16_row(lane);
        float val=red16(acc,lane);
        if (lane<16) g.y[size_t(slot)*g.y_ld+col]=
            (g.sorted && g.sorted[slot]<0) ? 0 : f32_to_bf16(val*s[col]);
        return;
    }
    const unsigned tok=frag_c(lane), row=slot+min(tok,count-1);
    const unsigned m=input(row), col=rt*16+acc_row(lane,0);
    f8v acc={};
#pragma unroll 1
    for (unsigned kb=0;kb<kb_count;++kb) {
        unsigned codes[16];
        unpack(kb,codes);
        Stage8 block[2];
        frag(codes,tr+wave*kTrBytes,lane,block);
        const auto xp=g.x+size_t(m)*g.x_ld+128*kb+frag_k0(lane);
        f8v raw={};
#pragma unroll
        for (unsigned k=0;k<8;++k) {
            const uint2 a=*(const uint2*)(xp+k*16);
            i2v b={int(a.x),int(a.y)};
            raw=mma_i8(frag_of(block[k/4],k%4),b,raw);
        }
        const auto d=__builtin_bit_cast(i8v,raw);
        const float scale=s[g.y_ld+kb]*g.xs[size_t(m)*g.xs_ld+kb];
#pragma unroll
        for (unsigned t=0;t<8;++t) acc[t]+=float(d[t])*scale;
    }
    if (tok<count) {
#pragma unroll
        for (unsigned t=0;t<8;++t)
            g.y[size_t(row)*g.y_ld+col+t]=(g.sorted && g.sorted[row]<0)
                ? 0 : f32_to_bf16(acc[t]*s[col+t]);
    }
}
