// SPDX-License-Identifier: Apache-2.0
// One unnormalised FWHT128 per A8 group, matching the checkpoint basis.
__global__ void transform(const uint16_t* src, int8_t* x, float* scales,
                          unsigned k, bool gated) {
    const unsigned t=threadIdx.x, row=blockIdx.x/(k/128), c=blockIdx.x%(k/128)*128+t;
    const auto p=src+size_t(row)*k*(gated?2:1)+c;
    float a=__uint_as_float(unsigned(*p)<<16);
    if (gated) a=a/(1.f+expf(-a))*__uint_as_float(unsigned(p[k])<<16);
    __shared__ float buf[128];
    for (unsigned h=1;h<128;h*=2) {
        buf[t]=a;
        __syncthreads();
        a=buf[t^h]+(t&h ? -a : a);
        __syncthreads();
    }
    buf[t]=fabsf(a);
    __syncthreads();
    for (unsigned h=64;h;h/=2) {
        if (t<h) buf[t]=fmaxf(buf[t],buf[t+h]);
        __syncthreads();
    }
    float scale=buf[0]/127.f;
    if (!t) scales[blockIdx.x]=scale;
    x[size_t(row)*k+c]=scale>0 ? int8_t(fminf(127.f,fmaxf(-127.f,nearbyintf(a/scale)))) : 0;
}

__global__ void combine(const uint16_t* down, const int32_t* inverse,
                        const float* weights, float* out) {
    const unsigned col=blockIdx.x*256+threadIdx.x, token=blockIdx.y;
    float sum=0;
#pragma unroll
    for (unsigned j=0;j<8;++j) {
        unsigned i=token*8+j;
        sum+=weights[i]*__uint_as_float(unsigned(down[size_t(inverse[i])*2048+col])<<16);
    }
    out[size_t(token)*2048+col]=sum;
}
