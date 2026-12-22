// SPDX-License-Identifier: Apache-2.0
#include "radeoncptc/codec.hpp"
#include <charconv>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string_view>

static unsigned number(std::string_view s) {
    unsigned n=0;
    const auto end=s.data()+s.size();
    auto r=std::from_chars(s.data(),end,n);
    if (r.ec!=std::errc{} || r.ptr!=end) throw std::invalid_argument("invalid integer");
    return n;
}
static void fresh(const char* path) {
    if (std::filesystem::exists(path)) throw std::invalid_argument("output exists");
}
int main(int argc, char** argv) try {
    const std::string_view op=argc>1?argv[1]:"";
    if (argc==7 && op=="encode") {
        unsigned n=number(argv[2]), k=number(argv[3]), b=number(argv[4]);
        const uint64_t size=uint64_t(n)*k;
        if (!size || n%128 || k%128 || size>(1ull<<32) || b<2 || b>4 ||
            size*4 != std::filesystem::file_size(argv[5]))
            throw std::invalid_argument("expected a valid NxK float32 matrix and 2 to 4 bits");
        fresh(argv[6]);
        std::vector<float> w(size);
        std::ifstream f(argv[5],std::ios::binary);
        f.exceptions(std::ios::badbit|std::ios::failbit);
        f.read(reinterpret_cast<char*>(w.data()),w.size()*4);
        rcptc::quantize(w.data(),n,k,b).save(argv[6]);
    } else if (argc==4 && op=="decode") {
        fresh(argv[3]);
        auto w=rcptc::Tensor::load(argv[2]).decode();
        std::ofstream f(argv[3],std::ios::binary);
        f.exceptions(std::ios::badbit|std::ios::failbit);
        f.write(reinterpret_cast<const char*>(w.data()),w.size()*4);
        f.close();
    } else if (argc==3 && op=="inspect") {
        auto t=rcptc::Tensor::load(argv[2]);
        std::cout<<"{\"n\":"<<t.n<<",\"k\":"<<t.k<<",\"bits\":"<<t.bits
                 <<",\"code_bytes\":"<<t.codes.size()<<"}\n";
    } else {
        std::cerr<<"rcptc encode N K BITS input.f32 output.rcptc\n"
                 <<"rcptc inspect input.rcptc\nrcptc decode input.rcptc output.f32\n";
        return op=="--help"?0:2;
    }
    return 0;
} catch (const std::exception& e) {
    std::cerr<<"rcptc: "<<e.what()<<'\n';
    return 1;
}
