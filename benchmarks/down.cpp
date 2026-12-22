// Compare the real plugin entry points on identical, deterministic expert runs.
// Use identical sorted top-8 assignments and synthetic operands. Timings include the
// map construction. Rotate the pointer tables to avoid hot-cache decode claims.
#include <hip/hip_runtime.h>
#include "r4d_args.h"
#include "r4d_iqr.h"
#include <cstring>
#include "radeoncptc/hip.h"
#include <cmath>
#include <stdexcept>
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cassert>
#include <dlfcn.h>
#include <fstream>
#include <numeric>
#include <random>
#include <vector>

using namespace r4d_iqr;
using std::vector;
#define HIP(x) do { auto status=(x); if(status!=hipSuccess) { \
  fprintf(stderr,"%d %s: %s\n",__LINE__,#x,hipGetErrorString(status)); std::abort(); } } while (0)
constexpr int K=256,N=2048,E=256,Tmax=2048*8;
constexpr Form fmt{kTrellisMad,4,0,16,0,kRowF32,7};
constexpr size_t ws=weight_bytes(fmt,N,K), ss=scale_bytes(fmt,N,K);

template<typename T> T* device(const vector<T>& v) {
    T* ptr=nullptr;
    HIP(hipMalloc(&ptr,v.size()*sizeof(T)));
    HIP(hipMemcpy(ptr,v.data(),v.size()*sizeof(T),hipMemcpyHostToDevice));
    return ptr;
}

struct Runner {
    RadLaunchFn fn;
    RadTensor t[10] = {};
    RadParam p[8] = {RAD_INT("N",N),RAD_INT("K",K),RAD_INT("top_k",8),
        RAD_INT("n_expert",E),RAD_INT("group",128),RAD_STR("a_order","sorted"),
        RAD_INT("a_group",128),RAD_STR("dtype","i8a8h")};
    RadArgs a = {t,9,p,8};
    uint8_t **ptrs[2];
    static constexpr int sets=32;

    void init(const char* so, int kind, uint8_t* w, uint8_t* s, int8_t* x, float* xs,
              int* ids, int* off, uint16_t* y, void* scratch) {
        void* lib=dlopen(so,RTLD_NOW|RTLD_LOCAL);
        if(!lib) {fprintf(stderr,"%s\n",dlerror()); std::abort();}
        fn=(RadLaunchFn)dlsym(lib,kind==0 ? "r4d_rad_moe_gemm_w4a8i8" : "r4d_rad_moe_gemm_iqr");
        if (!fn) throw std::runtime_error("missing plugin entry");
        a.scratch=scratch; a.scratch_bytes=1<<20;
        t[0]={x,RAD_I8,2,{0,K},{K,1}};
        t[1]={xs,RAD_F32,2,{0,2},{2,1}};
        t[4]={ids,RAD_I32,1,{0},{1}};
        t[5]={off,RAD_I32,1,{E+1},{1}};
        t[8]={y,RAD_BF16,2,{0,N},{N,1}};
        if(!kind) p[7]=RAD_STR("dtype","w4nl64a8i8h");
        const unsigned tag=word(fmt) | (kind==2 ? 1u<<27 : 0u);
        for(unsigned i=0;i<2;++i) {
            vector<uint8_t*> list;
            for(int q=0;q<sets;++q) for(int c=0;c<2;++c) for(int e=c;e<E;e+=2) {
                const auto id=(e+q*67)%E;
                list.push_back(i?s+ss*id:w+ws*id);
            }
            ptrs[i]=device(list);
            const unsigned dt = !kind ? unsigned(i?unsigned(RAD_F8E4M3):unsigned(R4D_DT_MOEW4))
                                      : (i?R4D_DT_IQR_S:R4D_DT_IQR_W)|tag;
            t[2+i]=t[6+i]={nullptr,dt,3,{E/2,N,K},{0,K,1}};
        }
    }
    void run(int T, int q, hipStream_t stream) {
        for(int j : {0,1,4,8}) t[j].shape[0]=T;
        for(int i=0;i<2;++i){
            t[i+2].data=ptrs[i]+(q%sets)*E;
            t[i+6].data=ptrs[i]+(q%sets)*E+E/2;
        }
        int rc=fn(&a,(RadStream)stream);
        if(rc!=0) { fprintf(stderr,"launch T=%d rc=%d\n",T,rc); std::abort(); }
    }
};

static void check(int rc) {
    if (rc) throw std::runtime_error(rcptc_error(rc));
}

int main(int argc,char** argv) try {
    const bool padded = argc > 1 && !std::strcmp(argv[argc-1],"--padded");
    if (padded) --argc;
    if (argc!=3 && argc!=4) {
        fprintf(stderr,"usage: down stock.so native.so [routed-ids.i32] [--padded]\n");
        return 2;
    }
    std::mt19937 rng(211);
    HIP(hipSetDevice(0));
    hipStream_t stream;
    HIP(hipStreamCreate(&stream));
    // Native plugin uses padded planes. The C ABI stores the same logical
    // values and rotates expert pointers over exactly E allocations per arm.
    const size_t words=padded ? ws/4 : N*K/8, gain=padded ? ss/4 : N+2;
    static_assert(ws>=N*K/2 && ss>=(N+2)*4);
    vector<uint8_t> codes(E*ws);
    vector<float> scales(E*ss/4);
    vector<uint32_t> compact(E*words);
    vector<float> gains(E*gain);
    for(auto& x:scales) x=.02f+float(rng()%999)/3000.f;
    for(int i=0;i<E;++i) {
        auto* dst=codes.data()+i*ws;
        for(int b=0;b<N*K/2;++b) dst[b]=uint8_t(rng());
        const uint32_t tag[2]={0x43505443u,0x9282a981u};
        std::memcpy(dst+aux_off(fmt,N,K),tag,8);
        std::memcpy(compact.data()+words*i,dst,words*4);
        std::memcpy(gains.data()+gain*i,scales.data()+i*(ss/4),gain*4);
    }
    auto* wc=device(compact);
    auto* sc=device(gains);
    auto* w=device(codes);
    auto* s=(uint8_t*)device(scales);
    auto* sa=device(vector<uint8_t>(E*ss,0x38));
    vector<int8_t> x(Tmax*K);
    vector<float> xs(Tmax*2);
    for(auto& v:x) v=int(rng()%255)-127;
    for(auto& v:xs) v=float(1+(rng()%999))/3000.f;
    auto* dx=device(x);
    auto* ds=device(xs);
    auto* off=device(vector<int>(E+1));
    auto* ids=device(vector<int>(Tmax));
    auto* y=device(vector<uint16_t>(Tmax*N));
    auto* scratch=device(vector<uint8_t>(1<<20));
    Runner plugin[2];
    plugin[0].init(argv[1],0,w,sa,dx,ds,ids,off,y,scratch);
    plugin[1].init(argv[2],2,w,s,dx,ds,ids,off,y,scratch);
    rcptc_plan* plans[Runner::sets]{};
    for(int q=0;q<Runner::sets;++q) {
        const uint32_t* weight_bank[E];
        const float* scale_bank[E];
        for (int i=0;i<E;++i) {
            auto id=(i+q*67)%E;
            weight_bank[i]=wc+words*id;
            scale_bank[i]=sc+gain*id;
        }
        check(rcptc_create_indexed(plans+q,N,K,E,nullptr,weight_bank,scale_bank));
    }
    hipEvent_t start,stop;
    HIP(hipEventCreate(&start)); HIP(hipEventCreate(&stop));
    vector<int> route(Tmax);
    if (argc==4) {
        std::ifstream f(argv[3],std::ios::binary);
        if (!f.read(reinterpret_cast<char*>(route.data()),Tmax*4) || f.peek()!=EOF)
            throw std::runtime_error("expected 2048 x 8 int32 expert IDs");
    } else {
        vector<int> pool(E);
        std::iota(pool.begin(),pool.end(),0);
        for(int i=0;i<Tmax;i+=8) {
            std::shuffle(pool.begin(),pool.end(),rng);
            std::copy_n(pool.begin(),8,route.begin()+i);
        }
    }
    for(int len: {1,4,16,32,33,128,257,1023,1024,2048}) {
        const int T=len*8;
        vector<int> ptr(E+1,0),slots(T);
        for(int i=0;i<T;++i) {
            if(unsigned(route[i])>=E) throw std::runtime_error("bad expert");
            ++ptr[route[i]+1];
        }
        std::partial_sum(ptr.begin(),ptr.end(),ptr.begin());
        std::iota(slots.begin(),slots.end(),0);
        std::stable_sort(slots.begin(),slots.end(),[&](int a,int b){return route[a]<route[b];});
        HIP(hipMemcpy(off,ptr.data(),(E+1)*4,hipMemcpyHostToDevice));
        HIP(hipMemcpy(ids,slots.data(),T*4,hipMemcpyHostToDevice));
        auto launch=[&](int c,int q) {
            if (c==2) check(rcptc_run_routed(plans[q],T,off,dx,ds,y,scratch,1<<20,stream));
            else plugin[c].run(T,q,stream);
        };
        vector<uint16_t> ref(T*N), got(T*N);
        for(int c=0;c<3;++c) {
            HIP(hipMemsetAsync(y,0xff,T*N*2,stream));
            launch(c,0);
            HIP(hipStreamSynchronize(stream));
            HIP(hipMemcpy(c==1?ref.data():got.data(),y,T*N*2,hipMemcpyDeviceToHost));
        }
        size_t mismatch=0;
        double l2=0,den=0;
        auto f32=[](uint16_t v) {
            uint32_t bits=uint32_t(v)<<16;
            float out;
            std::memcpy(&out,&bits,4);
            return double(out);
        };
        for(int i=0;i<T*N;++i) {
            const double a=f32(ref[i]), b=f32(got[i]);
            mismatch+=ref[i]!=got[i];
            l2+=(a-b)*(a-b);
            den+=a*a;
        }
        const double relative=std::sqrt(l2/den);
        fprintf(stderr,"tokens=%d mismatched=%zu/%d relative_l2=%.8g\n",len,mismatch,T*N,relative);
        if (!(relative<.004)) return 1;
        if(len!=1 && len!=4 && len!=257 && len!=2048) continue;
        for(int r=-2;r<9;++r) for(int j=0;j<3;++j) {
            int c=(r+3+j)%3;
            HIP(hipEventRecord(start,stream));
            for(int q=0;q<Runner::sets;++q) launch(c,q);
            HIP(hipEventRecord(stop,stream));
            HIP(hipEventSynchronize(stop));
            float ms;
            HIP(hipEventElapsedTime(&ms,start,stop));
            if(r>=0) printf("%d %d %c %.4f\n",len,r,"ANS"[c],ms*1000/Runner::sets);
            fflush(stdout);
        }
    }
    for(auto* plan:plans) check(rcptc_destroy(plan));
    HIP(hipEventDestroy(start)); HIP(hipEventDestroy(stop));
    HIP(hipStreamDestroy(stream));
    return 0;
} catch(const std::exception& e) {
    fprintf(stderr,"%s\n",e.what());
    return 1;
}
