// SPDX-License-Identifier: Apache-2.0
#include "radeoncptc/codec.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <fstream>
#include <limits>
#include <stdexcept>

namespace rcptc {
namespace {
constexpr int8_t book[] = {
    -127,-109,-98,-90,-84,-78,-74,-69,-65,-61,-58,-55,-51,-48,-45,-43,
    -40,-37,-34,-32,-29,-27,-24,-21,-19,-16,-14,-11,-8,-6,-3,0,
    3,6,8,11,14,16,19,21,24,27,29,32,34,37,40,43,45,48,51,55,58,61,65,69,74,78,84,90,98,109,127
};
constexpr double book_rms = 36.90489308475;
constexpr uint32_t version = 1;
constexpr size_t header_bytes = 32;
static_assert(sizeof(float) == 4 && std::numeric_limits<float>::is_iec559);
#if __BYTE_ORDER__ != __ORDER_LITTLE_ENDIAN__
#error "RadeonCPTC v1 requires little endian"
#endif

void require(bool condition, const char* msg) {
    if (!condition) throw std::invalid_argument(msg);
}
void check_bits(unsigned b) { require(b >= 2 && b <= 4, "expected 2, 3 or 4 bits"); }
size_t payload(uint32_t n, uint32_t k, unsigned b) {
    check_bits(b);
    require(n && k && n % 128 == 0 && k % 128 == 0, "N and K must be positive multiples of 128");
    require(uint64_t(n)*k <= (1ull<<32), "matrix exceeds the v1 limit");
    return size_t(n)*k/8*b;
}
unsigned index(uint16_t state) {
    uint32_t v = 0;
    for (int i = 0; i < 16; ++i) v = (v << 1) | ((state >> i) & 1);
    return (((v*0x9282u)&65535u)>>11) + (((v*0xa981u)&65535u)>>11);
}
const auto& indices() {
    static const auto lookup = [] {
        std::array<uint8_t,65536> table{};
        for (unsigned i=0;i<table.size();++i) table[i] = index(i);
        return table;
    }();
    return lookup;
}
unsigned symbol(const Tensor& t, size_t pos) {
    const size_t bit = pos*t.bits, byte = bit/8;
    unsigned pair = t.codes[byte];
    if ((bit&7)+t.bits>8) pair |= unsigned(t.codes[byte+1])<<8;
    return (pair>>(bit&7)) & ((1u<<t.bits)-1);
}
uint32_t checksum(const Tensor& t) {
    uint32_t h = 2166136261u;
    auto add = [&](const void* p, size_t bytes) {
        auto b = static_cast<const uint8_t*>(p);
        for (size_t i=0;i<bytes;i++) h = (h ^ b[i])*16777619u;
    };
    add(&t.n,4); add(&t.k,4); add(&t.bits,4);
    add(t.rows.data(),t.rows.size()*4); add(t.groups.data(),t.groups.size()*4);
    add(t.codes.data(),t.codes.size());
    return h;
}
}  // namespace

void validate_book(const uint8_t* table,const uint8_t* marker) {
    const uint32_t tag[]={0x43505443,0x9282a981};
    require(table && marker && !std::memcmp(table,book,sizeof(book)) &&
            !std::memcmp(marker,tag,sizeof(tag)), "unknown CPTC4 book or marker");
}
int8_t level(uint16_t state) { return book[index(state)]; }

std::vector<uint8_t> encode_column(const float* x, unsigned bits) {
    check_bits(bits);
    require(x != nullptr, "missing column");
    for (unsigned i=0;i<128;++i)
        require(std::isfinite(x[i]) && std::abs(x[i])<=1.e12f, "invalid normalized weight");
    const auto& table = indices();
    const unsigned states=1u<<(16-bits), fan=1u<<bits, mask=states-1;
    std::vector<float> prev(states), next(states);
    std::vector<uint8_t> trace(128*states);
    unsigned boundary = 0;
    // The first unconstrained pass estimates the cut state. The second is
    // optimal for that boundary, with the final and initial contexts equal.
    for (int pass=0;pass<2;++pass) {
        if (pass) {
            std::fill(prev.begin(),prev.end(),std::numeric_limits<float>::infinity());
            prev[boundary] = 0;
        }
        for (int t=0;t<128;++t) {
            float costs[63];
            for (unsigned j=0;j<63;++j) {
                const float d=x[t]-book[j];
                costs[j] = d*d;
            }
            std::fill(next.begin(),next.end(),std::numeric_limits<float>::infinity());
            for (unsigned h=0;h<fan;++h) {
                for (unsigned s=0;s<states;++s) {
                    const unsigned w=(h<<(16-bits))|s;
                    const float cost=prev[w>>bits]+costs[table[w]];
                    if (cost < next[s]) {
                        next[s]=cost;
                        if (pass) trace[t*states+s]=uint8_t(h);
                    }
                }
            }
            prev.swap(next);
        }
        if (!pass) boundary=unsigned(std::min_element(prev.begin(),prev.end())-prev.begin());
    }
    unsigned state=boundary;
    std::vector<uint8_t> result(128);
    for (int i=127;i>=0;--i) {
        result[i]=uint8_t(state & (fan-1));
        state=((unsigned(trace[i*states+state])<<(16-bits))|state)>>bits;
    }
    if ((state&mask)!=boundary) throw std::logic_error("broken circular path");
    return result;
}

Tensor quantize(const float* weights, uint32_t n, uint32_t k, unsigned bits) {
    const auto bytes=payload(n,k,bits);
    require(weights!=nullptr, "missing weights");
    Tensor t{n,k,bits,std::vector<float>(n),std::vector<float>(k/128,1),std::vector<uint8_t>(bytes)};
    for (unsigned i=0;i<n;++i) {
        double sum=0;
        for (unsigned j=0;j<k;++j) {
            const double x=weights[size_t(i)*k+j];
            require(std::isfinite(x), "nonfinite weight");
            sum+=x*x;
        }
        t.rows[i]=sum==0 ? 0.f : std::max(float(std::sqrt(sum/k)/book_rms),std::numeric_limits<float>::min());
    }
    // Parallelize by independent column bytes. Eight symbols occupy exactly
    // 'bits' bytes even for 3-bit streams, so no two workers update a byte.
    const int64_t units=int64_t(n/128)*(k/8);
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
    for (int64_t u=0;u<units;++u) {
        const unsigned base=(u/(k/8))*128, col=(u%(k/8))*8;
        for (unsigned c=col;c<col+8;++c) {
            float x[128];
            for (unsigned q=0;q<128;++q) x[q]=t.rows[base+q] ? weights[size_t(base+q)*k+c]/t.rows[base+q] : 0;
            auto codes=encode_column(x,bits);
            for (unsigned q=0;q<128;++q) {
                const size_t at=(size_t(base+q)*k+c)*bits;
                const unsigned v=unsigned(codes[q])<<(at&7);
                t.codes[at/8]|=uint8_t(v);
                if ((at&7)+bits>8) t.codes[at/8+1]|=uint8_t(v>>8);
            }
        }
    }
    return t;
}

void Tensor::validate() const {
    const size_t bytes=payload(n,k,bits);
    require(rows.size()==n && groups.size()==k/128 && codes.size()==bytes,"inconsistent planes");
    for (auto v:rows) require(std::isfinite(v) && v>=0,"invalid row scale");
    for (auto v:groups) require(std::isfinite(v),"invalid group scale");
}

std::vector<int8_t> Tensor::levels() const {
    validate();
    std::vector<int8_t> out(size_t(n)*k);
    for (uint32_t i=0;i<n;i+=128) for (uint32_t c=0;c<k;++c) {
        unsigned state=0;
        for (int r=128-int((15+bits)/bits);r<256;++r) {
            const size_t pos=size_t(i+(r&127))*k+c;
            state=((state<<bits)|symbol(*this,pos))&65535u;
            if (r>=128) out[pos]=book[indices()[state]];
        }
    }
    return out;
}
std::vector<float> Tensor::decode() const {
    auto q=levels();
    std::vector<float> out(q.size());
    for (size_t j=0;j<out.size();++j) out[j]=q[j]*(rows[j/k]*groups[(j%k)/128]);
    return out;
}
std::vector<uint32_t> Tensor::device_words() const {
    validate();
    require(bits==4,"HIP layout requires CPTC4");
    std::vector<uint32_t> words(size_t(n)*k/8);
    for (uint32_t rt=0;rt<n/16;++rt) for (uint32_t c=0;c<k;++c) {
        const size_t unit=(size_t(rt)*(k/128)+c/128)*256;
        for (unsigned half=0;half<2;++half) {
            uint32_t v=0;
            for (unsigned q=0;q<8;++q) {
                unsigned s=symbol(*this,size_t(rt*16+15-8*half-q)*k+c);
                for (unsigned j=0;j<4;++j) v=(v<<1)|((s>>j)&1);
            }
            words[unit+128*half+c%128]=v;
        }
    }
    return words;
}
std::vector<float> Tensor::device_scales() const {
    validate();
    auto scales=rows;
    scales.insert(scales.end(),groups.begin(),groups.end());
    return scales;
}

void Tensor::save(const std::string& path) const {
    validate();
    std::ofstream f(path,std::ios::binary);
    f.exceptions(std::ios::badbit|std::ios::failbit);
    const uint32_t hdr[8]={0x54504352,0x00000043,version,n,k,bits,checksum(*this),0};
    f.write(reinterpret_cast<const char*>(hdr),header_bytes);
    f.write(reinterpret_cast<const char*>(rows.data()),rows.size()*4);
    f.write(reinterpret_cast<const char*>(groups.data()),groups.size()*4);
    f.write(reinterpret_cast<const char*>(codes.data()),codes.size());
    f.close();
}
Tensor Tensor::load(const std::string& path) {
    std::ifstream f(path,std::ios::binary|std::ios::ate);
    f.exceptions(std::ios::badbit|std::ios::failbit);
    const auto length=f.tellg();
    f.seekg(0);
    uint32_t h[8];
    f.read(reinterpret_cast<char*>(h),header_bytes);
    require(h[0]==0x54504352 && h[1]==0x43 && h[2]==version && !h[7],"unknown format");
    Tensor t{h[3],h[4],h[5],{},{},{}};
    const size_t bytes=payload(t.n,t.k,t.bits);
    require(length==std::streamoff(header_bytes+bytes+4ull*(t.n+t.k/128)),"wrong file size");
    t.rows.resize(t.n); t.groups.resize(t.k/128); t.codes.resize(bytes);
    f.read(reinterpret_cast<char*>(t.rows.data()),t.rows.size()*4);
    f.read(reinterpret_cast<char*>(t.groups.data()),t.groups.size()*4);
    f.read(reinterpret_cast<char*>(t.codes.data()),bytes);
    require(checksum(t)==h[6],"checksum mismatch");
    t.validate();
    return t;
}
}  // namespace rcptc
