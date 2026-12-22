#include "radeoncptc/codec.hpp"
#include <cmath>
#include <cstdio>
#include <limits>
#include <random>
#include <stdexcept>

#define CHECK(x) do { if (!(x)) throw std::runtime_error(#x); } while(0)
template<class F> void rejects(F f) {
    try { f(); } catch (const std::invalid_argument&) { return; }
    throw std::runtime_error("expected invalid input");
}

int main() {
    // Independent packing oracle: read every bit back across circular seams.
    std::mt19937 gen(123);
    for (unsigned b: {2,3,4}) {
        rcptc::Tensor t{256,256,b,{},{},{}};
        t.rows.assign(256,.5f);
        t.groups={.75f,2.0f};
        t.codes.resize(256*256*b/8);
        for (auto& v:t.codes) v=uint8_t(gen());
        auto y=t.decode();
        for (unsigned r=0;r<256;++r) for (unsigned c=0;c<256;++c) {
            unsigned state=0;
            for (unsigned i=0;i<16;++i) {
                unsigned row=(r&128)+((r-i/b)&127);
                unsigned pos=(row*256+c)*b+i%b;
                state |= ((t.codes.at(pos/8)>>(pos%8))&1u)<<i;
            }
            CHECK(y[r*256+c]==rcptc::level(state)*.5f*t.groups[c/128]);
        }
        if (b!=4) rejects([&]{ t.device_words(); });
        else CHECK(t.device_words().size()==8192);
        t.codes.pop_back();
        rejects([&]{ t.validate(); });
        float samples[128]{};
        for (auto& v:samples) v=float(int(gen()%127)-63);
        auto path=rcptc::encode_column(samples,b);
        unsigned state=0;
        double s=0,r=0;
        for(int i=0;i<256;++i) {
            CHECK(path[i%128]<(1u<<b));
            state=((state<<b)|path[i%128])&65535;
            if(i>=128) {
                const double v=samples[i-128];
                s+=v*v;
                r+=std::pow(v-rcptc::level(state),2);
            }
        }
        CHECK(r/s<.2);
    }
    float x[128]{};
    rejects([&]{rcptc::encode_column(x,5);});
    rejects([&]{rcptc::quantize(x,1,128);});
    x[3]=std::numeric_limits<float>::infinity();
    rejects([&]{rcptc::encode_column(x,4);});
    // Exhaustive oracle digest locked to the original 65,536-entry table.
    uint32_t digest=2166136261u;
    for(unsigned s=0;s<65536;++s) digest=(digest^uint8_t(rcptc::level(s)))*16777619u;
    CHECK(digest==0x70110ff5u);
    std::puts("PASS 65536 states, 2/3/4-bit circular streams and input checks");
}
