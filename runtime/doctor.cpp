// SPDX-License-Identifier: Apache-2.0
// Query HIP through its headers, keeping versioned structures out of ctypes.
#include <hip/hip_runtime_api.h>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <string>

static void check(hipError_t status) {
    if (status!=hipSuccess) throw std::runtime_error(hipGetErrorString(status));
}

static std::string quote(const char* p) {
    std::string s="\"";
    for (;*p;++p) {
        if (*p=='"' || *p=='\\') s+='\\';
        if (static_cast<unsigned char>(*p)>=32) s+=*p;
    }
    return s+'"';
}

int main() try {
    int count=0;
    check(hipGetDeviceCount(&count));
    if (!count) throw std::runtime_error("no visible HIP device");
    std::printf("[");
    for (int i=0;i<count;++i) {
        hipDeviceProp_t prop{};
        check(hipGetDeviceProperties(&prop,i));
        check(hipSetDevice(i));
        size_t free=0,total=0;
        check(hipMemGetInfo(&free,&total));
        const bool matches=!std::strncmp(prop.gcnArchName,"gfx1201",7) &&
                           (prop.gcnArchName[7]==0 || prop.gcnArchName[7]==':') &&
                           prop.warpSize==32;
        std::printf("%s{\"device\":%d,\"name\":%s,\"arch\":%s,\"wave\":%d,"
                    "\"supported\":%s,\"bytes\":%zu,\"free\":%zu,\"peers\":[",
                    i?",":"",i,quote(prop.name).c_str(),quote(prop.gcnArchName).c_str(),
                    prop.warpSize,matches?"true":"false",total,free);
        bool first=true;
        for (int j=0;j<count;++j) if (i!=j) {
            int access=0;
            check(hipDeviceCanAccessPeer(&access,i,j));
            if (access) {
                std::printf("%s%d",first?"":",",j);
                first=false;
            }
        }
        std::printf("]}");
    }
    std::printf("]\n");
    return 0;
} catch (const std::exception& e) {
    std::fprintf(stderr,"HIP check failed: %s\n",e.what());
    return 1;
}
