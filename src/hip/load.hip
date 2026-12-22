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
