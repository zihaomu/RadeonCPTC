// SPDX-License-Identifier: Apache-2.0
#include "../src/rad.hpp"
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iostream>
#include <stdexcept>

namespace {
std::vector<uint8_t> data(248+16+136+16+568+8);
template<class T=uint64_t> void put(size_t at, T v) {
    std::memcpy(data.data()+at,&v,sizeof(v));
}
void write_file(const char* path) {
    std::ofstream f(path,std::ios::binary);
    f.exceptions(std::ios::badbit|std::ios::failbit);
    f.write(reinterpret_cast<const char*>(data.data()),data.size());
}
void reject(const char* path) {
    write_file(path);
    try { rcptc::Rad r(path); }
    catch(const std::runtime_error&) { return; }
    throw std::runtime_error("accepted invalid RAD");
}
}

int main(int argc,char** argv) try {
    if(argc!=2) return 2;
    const char* path=argv[1];
    const uint64_t entry=264, plane=entry+136, enc=plane+16, payload=enc+568;
    put(0,0x231444152ull);
    put(8,data.size());
    const uint64_t sections[]={248,16,entry,0,entry,1,plane,1,enc,1,payload,0,payload,0,payload,8};
    std::memcpy(data.data()+56,sections,sizeof(sections));
    std::memcpy(data.data()+248,"scalar",7);
    put<uint32_t>(entry+28,1);
    put(entry+32,1ull);
    put<uint32_t>(entry+92,1);
    put(entry+104,payload);
    put(entry+112,8ull);
    put(plane,payload);
    put(plane+8,8ull);
    std::memcpy(data.data()+enc,"plain",6);
    put<uint32_t>(enc+48,1);
    put<uint32_t>(enc+56+24,12);
    write_file(path);
    {
        rcptc::Rad r(path);
        auto& rec=r.get("scalar");
        if (rec.shape!=std::vector<uint64_t>{1} || rec.scheme!="plain" ||
            rec.planes.size()!=1 || rec.planes[0].bytes!=8 || rec.planes[0].type!=12)
            throw std::runtime_error("invalid scalar");
    }
    for(auto offset : {uint64_t(8),uint64_t(12*8),entry,entry+96,entry+104,plane,plane+8}) {
        auto before=data;
        put(offset,UINT64_MAX);
        reject(path);
        data.swap(before);
    }
    data.pop_back();
    reject(path);
    std::remove(path);
} catch (const std::exception& e) {
    std::cerr<<e.what()<<"\n";
    return 1;
}
