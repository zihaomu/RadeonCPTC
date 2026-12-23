// SPDX-License-Identifier: Apache-2.0
#include "rad.hpp"
#include <sys/mman.h>
#include <fcntl.h>
#include <unistd.h>
#include <sys/stat.h>
#include <cstring>
#include <stdexcept>
#include <algorithm>

namespace rcptc {
namespace {
using Byte = unsigned char;
void require(bool ok, const char* why) {
    if (!ok) throw std::runtime_error(why);
}
template<class T=uint64_t> T read(const Byte* p) {
    T t;
    std::memcpy(&t,p,sizeof(t));
    return t;
}
std::string field(const Byte* p,size_t n) {
    auto end=static_cast<const Byte*>(std::memchr(p,0,n));
    require(end,"unterminated RAD field");
    return {reinterpret_cast<const char*>(p),size_t(end-p)};
}
}
Rad::Rad(const char* path) {
    int fd=open(path,O_RDONLY|O_CLOEXEC);
    require(fd>=0,"cannot open checkpoint");
    struct stat s{};
    if (fstat(fd,&s) || !S_ISREG(s.st_mode) || s.st_size<248) {
        close(fd);
        throw std::runtime_error("invalid checkpoint size");
    }
    bytes_=s.st_size;
    data_=static_cast<const Byte*>(mmap(nullptr,bytes_,PROT_READ,MAP_PRIVATE,fd,0));
    close(fd);
    require(data_!=MAP_FAILED,"cannot map checkpoint");
    try { parse(); } catch (...) { munmap(const_cast<Byte*>(data_),bytes_); throw; }
}
Rad::~Rad() { munmap(const_cast<Byte*>(data_),bytes_); }
void Rad::parse() {
    require(read(data_)==0x231444152ull && read(data_+8)==bytes_,"expected complete RAD v2");
    auto h=[&](int i){return read(data_+8*(i-1));};
    for(int i=24;i<32;++i) require(!h(i),"unsupported RAD extensions");
    size_t end=248;
    constexpr size_t strides[]={1,24,136,16,568,1,1,1};
    for(int i=8;i<=22;i+=2) {
        auto pos=h(i),count=h(i+1),stride=strides[(i-8)/2];
        require(end<=pos && pos<=bytes_ && count<=(bytes_-pos)/stride,"bad RAD section");
        end=pos+count*stride;
    }
    require(end==bytes_ && h(13)<=1000000,"bad RAD payload or tensor count");
    size_t prev=h(22), index=0;
    for(size_t i=0;i<h(13);++i) {
        auto e=data_+h(12)+136*i;
        auto name=read(e),pos=read(e+104),len=read(e+112);
        auto enc=read<uint32_t>(e+24),nd=read<uint32_t>(e+28),np=read<uint32_t>(e+92);
        require(name<h(9) && enc<h(17) && nd && nd<=6,"bad RAD record");
        auto key=field(data_+h(8)+name,std::min<uint64_t>(4096,h(9)-name));
        require(!key.empty() && np && np<=8 && index==read(e+96) && np<=h(15)-index,
                "bad RAD plane index");
        require(pos>=prev && pos<=bytes_ && len<=bytes_-pos,"overlapping RAD tensors");
        auto descriptor=data_+h(16)+568*enc;
        require(read<uint32_t>(descriptor+48)==np,"descriptor plane count mismatch");
        Record r{field(descriptor,24),field(descriptor+24,24),{},{}};
        for(unsigned j=0;j<nd;++j) {
            auto dim=read(e+32+8*j);
            require(dim && dim<=INT64_MAX,"invalid RAD shape");
            r.shape.push_back(dim);
        }
        prev=pos;
        for(unsigned j=0;j<np;++j,++index) {
            auto p=data_+h(14)+16*index;
            auto first=read(p),n=read(p+8);
            require(n && first>=prev && first<=pos+len && n<=pos+len-first,"bad RAD plane");
            r.planes.push_back({data_+first,n,read<uint32_t>(descriptor+56+64*j+24)});
            prev=first+n;
        }
        prev=pos+len;
        require(records_.emplace(key,std::move(r)).second,"duplicate RAD record");
    }
    require(index==h(15),"unused RAD planes");
}
const Record& Rad::get(const std::string& name) const {
    auto it=records_.find(name);
    if(it==records_.end()) throw std::runtime_error("missing tensor "+name);
    return it->second;
}
Tensor Rad::down(unsigned layer,unsigned expert,unsigned rank,unsigned tp) const {
    require((tp==1 || tp==2) && rank<tp,"invalid TP slice");
    const auto& r=get("blk."+std::to_string(layer)+".ffn_down_exps."+std::to_string(expert)+".weight");
    const auto& p=r.planes;
    require(r.shape==std::vector<uint64_t>{2048,512} && r.scheme=="cptc16q5" &&
            r.transform=="fwht128" && p.size()==5,"expected CPTC4 Down");
    constexpr size_t sizes[]={524288,8192,63,8,16};
    for(unsigned i=0;i<5;++i) require(p[i].bytes==sizes[i],"bad CPTC4 plane size");
    validate_book(p[2].data,p[3].data);
    unsigned k=512/tp;
    Tensor t{2048,k,4,std::vector<float>(2048),std::vector<float>(k/128),std::vector<uint8_t>(2048*k/2)};
    std::memcpy(t.rows.data(),p[1].data,8192);
    std::memcpy(t.groups.data(),p[4].data+rank*k/32,k/32);
    for(int i=0;i<2048;++i)
        std::memcpy(t.codes.data()+i*k/2,p[0].data+i*256+rank*k/2,k/2);
    t.validate();
    return t;
}
}
