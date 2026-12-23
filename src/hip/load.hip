// SPDX-License-Identifier: Apache-2.0
#include "radeoncptc/codec.hpp"
#include "radeoncptc/hip.h"
#include <algorithm>
#include <hip/hip_runtime_api.h>
#include <new>

extern "C" int rcptc_load_host(const char* path,uint32_t* words,size_t nw,float* scales,size_t ns) {
    return rcptc_load_matrix(path,2048,256,words,nw,scales,ns);
}

extern "C" int rcptc_load_matrix(const char* path,uint32_t n,uint32_t k,uint32_t* words,
                                  size_t nw,float* scales,size_t ns) try {
    if (!path || !words || !scales || nw<size_t(n)*k/8 || ns<size_t(n)+k/128) return hipErrorInvalidValue;
    auto t=rcptc::Tensor::load(path);
    if (t.n!=n || t.k!=k || t.bits!=4) return hipErrorInvalidValue;
    const auto w=t.device_words();
    const auto s=t.device_scales();
    std::copy(w.begin(),w.end(),words);
    std::copy(s.begin(),s.end(),scales);
    return hipSuccess;
} catch(const std::bad_alloc&) {
    return hipErrorOutOfMemory;
} catch(...) {
    return hipErrorInvalidValue;
}

// Private interface to the Python ROCm executor. A record borrows the mapping,
// so callers copy all device weights before releasing their Rad handle.
#include "../rad.hpp"
#include <cstring>
extern "C" rcptc::Rad* rcptc_rad_open(const char* path) try {
    return path ? new rcptc::Rad(path) : nullptr;
} catch(...) { return nullptr; }
extern "C" void rcptc_rad_close(rcptc::Rad* handle) { delete handle; }
extern "C" int rcptc_rad_view(const rcptc::Rad* handle,const char* key,uint64_t* shape,
                              rcptc::Plane* planes,char* scheme,char* basis) try {
    if(!handle || !key || !shape || !planes || !scheme || !basis) return -1;
    const auto& r=handle->get(key);
    std::copy(r.shape.begin(),r.shape.end(),shape);
    std::copy(r.planes.begin(),r.planes.end(),planes);
    std::strcpy(scheme,r.scheme.c_str());
    std::strcpy(basis,r.transform.c_str());
    return int(r.planes.size());
} catch(...) { return -1; }
extern "C" int rcptc_book(int8_t* out) {
    if (!out) return -1;
    for(unsigned s=0;s<65536;++s) out[s]=rcptc::level(s);
    return 0;
}
