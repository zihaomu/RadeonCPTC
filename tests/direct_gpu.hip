// SPDX-License-Identifier: Apache-2.0
#include "../src/direct/dflash.hpp"
#include "../src/direct/weights.hpp"
#include "../benchmarks/direct_verify8.hpp"
#include "../benchmarks/direct_sparse.hpp"
#include "../benchmarks/direct_panels.hpp"
#include <numeric>
#include <random>

namespace {
using namespace direct;

template<class T> std::vector<T> host(const T* ptr,size_t count) {
    std::vector<T> ret(count);
    check(hipMemcpy(ret.data(),ptr,count*sizeof(T),hipMemcpyDeviceToHost));
    return ret;
}

// Exercise the actual graph builder and replay with two streams on one
// device. This checks packet ordering, dynamic inputs and failure cleanup.
// Cross-device P2P must additionally be tested with two physical devices.
__global__ void graph_add(const int* input,int* output,int n) {*output=*input+n;}
__global__ void graph_sum(const int* a,const int* b,int* out) {*out=*a+*b;}
struct Loopback {
    Stream stream;
    Fence ready,done;
    int* packet;
    int calls=0;
    bool local_first=false;
    template<class F> void issue(hipStream_t primary,Dispatch data,F project,const DeviceGraph* early) {
        ready.record(primary);
        if(early) early->launch(primary);
        ready.wait(stream.s);
        if(!data.published) check(hipMemcpyAsync(packet,data.request,data.send_bytes,hipMemcpyDeviceToDevice,stream.s));
        project(stream.s);
        check(hipMemcpyAsync(data.destination,data.reply,data.receive_bytes,hipMemcpyDeviceToDevice,stream.s));
        done.record(stream.s);
        ++calls;
    }
    void join(hipStream_t primary) {done.wait(primary);}
};

void check_window_tiles() {
    Arena arena(2<<20);
    auto ids=arena.take<int>(64),ends=arena.take<int>(256),inverse=arena.take<int>(64);
    auto tiles=arena.take<Tile>(65);
    auto tokens=arena.take<int>(64);
    std::mt19937 rng(5123);
    std::vector<int> order(64),source(64),experts(256);
    std::iota(experts.begin(),experts.end(),0);
    for(int run=0;run<20;run++) {
        for(int r=0;r<8;r++) {
            if(!run) for(int j=0;j<8;j++) source[r*8+j]=255-j*32;
            else if(run==1) for(int j=0;j<8;j++) source[r*8+j]=4*(r*8+j);
            else {
                std::shuffle(experts.begin(),experts.end(),rng);
                std::copy_n(experts.begin(),8,source.begin()+r*8);
            }
        }
        check(hipMemcpy(ids,source.data(),256,hipMemcpyHostToDevice));
        window_tiles<<<1,256>>>(ids,ends,inverse,tiles,tokens);
        check(hipGetLastError());
        auto t=host(tiles,65);
        auto bounds=host(ends,256),permutation=host(inverse,64),inputs=host(tokens,64);
        std::iota(order.begin(),order.end(),0);
        std::stable_sort(order.begin(),order.end(),[&](int a,int b){return source[a]<source[b];});
        int row=0,n=0;
        for(int e=0;e<256;e++) {
            if(row<64 && source[order[row]]==e) {
                ++n;
                require(t[n].expert==e && t[n].start==row,"window tile start");
            }
            while(row<64 && source[order[row]]==e) {
                require(permutation[order[row]]==row && inputs[row]==order[row]/8,"window permutation");
                ++row;
            }
            require(bounds[e]==row,"window tile end");
        }
        require(n==t[0].expert,"occupied window tiles");
    }
}

void check_graph_sequence() {
    Stream main;
    Arena arena(1<<16);
    auto ptr=arena.take<int>(7);
    Loopback peer;
    peer.packet=ptr+5;
    Graph plan;
    {
        Graph::Builder recording(plan,main.s);
        for(int i=0;i<3;i++) {
            graph_add<<<1,1,0,main.s>>>(ptr,ptr+1,i);
            recording.issue({ptr+1,ptr+6,ptr+2,sizeof(int),sizeof(int)},[&](DeviceGraph& remote) {
                Capture capture;
                capture.begin(peer.stream.s);
                graph_add<<<1,1,0,peer.stream.s>>>(peer.packet,ptr+6,10);
                capture.finish(remote);
            });
            graph_add<<<1,1,0,main.s>>>(ptr+1,ptr+3,2);
            recording.join();
            graph_sum<<<1,1,0,main.s>>>(ptr+2,ptr+3,ptr);
        }
        recording.finish();
    }
    require(!peer.calls && plan.steps.size()==3,"capture dispatched a packet");
    JoinTrace trace;
    for(int x:{7,-12,91,0,12,-10,-18,45}) {
        peer.local_first=!peer.local_first;
        check(hipMemcpy(ptr,&x,sizeof(x),hipMemcpyHostToDevice));
        plan.replay(main.s,&peer,&trace);
        main.wait();
        int expected=x;
        for(int i=0;i<3;i++) expected=2*(expected+i)+12;
        require(host(ptr,1)[0]==expected,"segmented graph replay mismatch");
    }
    require(trace.active==3 && trace.calls==8,"sample graph joins");
    trace.report(8);
    require(!trace.active && peer.calls==24,"incorrect replay accounting");
    bool failed=false;
    try {
        Graph broken;
        Graph::Builder recording(broken,main.s);
        recording.join();
    } catch(const std::exception&) {failed=true;}
    hipStreamCaptureStatus status{};
    check(hipStreamIsCapturing(main.s,&status));
    require(failed && status==hipStreamCaptureStatusNone,"failed graph capture was not unwound");
}

// Expert IDs 0..7 in deliberately non-sorted order. The other 248 runs are
// empty, so neither implementation may access weights for them.
template<int N,int K>
void check_mv() {
    Arena space(48<<20);
    std::mt19937 rng(713);
    std::vector<unsigned> words(N*K);
    std::vector<float> scales(8*(N+K/128)),xs(8*K/128);
    std::vector<I> table(65536),a(8*K);
    for(auto& w:words) w=rng();
    for(auto& s:scales) s=(1+rng()%100)*0.00031f;
    for(auto& s:xs) s=(1+rng()%100)*0.00019f;
    for(auto& v:a) v=int(rng()%255)-127;
    for(int i=0;i<65536;i++) table[i]=N==2048?rcptc::level(i):I(int(rng()%255)-127);
    auto load=[&](auto& x) {
        return space.upload<typename std::decay_t<decltype(x)>::value_type>(x.data(),x.size());
    };
    Expert bank{load(words),load(scales),load(table)};
    std::vector<int> ids{2,7,0,1,3,6,4,5},ends(256,8);
    for(int i=0;i<8;i++) ends[i]=i+1;
    auto routes=load(ids);
    auto quant=load(a);
    auto gain=load(xs);
    auto ref=space.take<B>(8*N),got=space.take<B>(8*N);
    auto offsets=load(ends);
    quantized(nullptr,bank,offsets,8,N,K,quant,gain,ref);
    expert_mv<N,K><<<dim3(N/8,8),128>>>(bank,routes,routes,quant,gain,got);
    check(hipGetLastError());
    require(host(ref,8*N)==host(got,8*N),"expert GEMV differs from WMMA");
    auto tiles=space.take<Tile>(1+tile_capacity(8));
    pack_tiles<<<1,256>>>(offsets,tiles);
    auto cache=space.take<I>(8*N*K);
    materialize<<<dim3(N*K/8/256,8),256>>>(bank.codes,bank.book,cache,K,offsets);
    bank.cache=cache;
    auto candidate=space.take<B>(8*N);
    if constexpr(K==512) {
        expert_tiles<N,K,false,false,true><<<dim3(N/64,8),128>>>(
            offsets,tiles,bank,quant,gain,candidate,N,0,0,nullptr);
        require(host(ref,8*N)==host(candidate,8*N),"register CPTC4 WMMA drift");
        // All eight verifier positions may route to the same expert.
        std::vector<int> uniform(256,8);
        auto same=load(uniform);
        pack_tiles<<<1,256>>>(same,tiles);
        tile_mm<N,K,false>(nullptr,same,tiles,8,bank,quant,gain,got);
        expert_tiles<N,K,false,false,true><<<dim3(N/64,8),128>>>(
            same,tiles,bank,quant,gain,candidate,N,0,0,nullptr);
        require(host(got,8*N)==host(candidate,8*N),"eight active register rows drift");
        pack_tiles<<<1,256>>>(offsets,tiles);
    } else {
        std::vector<int> mapping{3,1,3,1,0,2,2,0};
        for(bool single:{false,true}) {
            if(single) std::fill(mapping.begin(),mapping.end(),0);
            std::vector<I> repeated(8*K);
            std::vector<float> gains(8*K/128);
            for(int i=0;i<8;i++) {
                std::copy_n(a.data()+mapping[i]*K,K,repeated.data()+i*K);
                std::copy_n(xs.data()+mapping[i]*K/128,K/128,gains.data()+i*K/128);
            }
            tile_mm<N,K,false>(nullptr,offsets,tiles,8,bank,load(repeated),load(gains),got);
            auto map=load(mapping);
            // Protected experts still consume BF16, even when their route
            // shares the same token as several quantized experts.
            std::vector<B> original(4*K),distributed(8*K);
            for(auto& v:original) v=pack_bf(float(int(rng()%11)-5));
            for(int i=0;i<8;i++) std::copy_n(original.data()+mapping[i]*K,K,distributed.data()+i*K);
            Matrix protect{load(original),4,K};
            std::vector<int> uniform(256,8);
            auto range=load(uniform);
            auto dup=load(distributed);
            auto ref_test=space.take<B>(64);
            protected_mv<<<dim3(1,8),256>>>(dup,Matrix{dup,8,K},candidate,range,0);
            protected_mv<<<dim3(1,8),256>>>(protect.data,Matrix{dup,8,K},ref_test,range,0,map);
            require(host(candidate,64)==host(ref_test,64),"protected BF16 token remap");
            tile_mm<N,K,false>(nullptr,offsets,tiles,8,bank,quant,gain,candidate,N,0,0,map);
            require(host(got,8*N)==host(candidate,8*N),"routed GU drift");
            tile_mm<N,K,true>(nullptr,offsets,tiles,8,bank,quant,gain,candidate,N,0,0,map);
            require(host(got,8*N)==host(candidate,8*N),"cached GU drift");
            if(single) {
                expert_mv<N,K><<<dim3(N/8,8),128>>>(bank,routes,routes,quant,gain,candidate,true);
                require(host(got,8*N)==host(candidate,8*N),"single token GU drift");
            }
        }
    }
    tile_mm<N,K,true>(nullptr,offsets,tiles,8,bank,quant,gain,candidate);
    require(host(ref,8*N)==host(candidate,8*N),"cached tiles differ from WMMA");
    tile_mm<N,K,false>(nullptr,offsets,tiles,8,bank,quant,gain,got);
    require(host(ref,8*N)==host(got,8*N),"packed tiles differ from WMMA");
    cached_mv<N,K><<<dim3(N/8,8),128>>>(bank,routes,routes,quant,gain,candidate,N);
    require(host(ref,8*N)==host(candidate,8*N),"cached GEMV differs from WMMA");
    // The second rank owns expert ids 128..255, with local scale and
    // weight indices starting at zero. Both dispatches must remap them.
    auto other=ids;
    for(auto& id:other) id+=128;
    auto remote=load(other);
    std::vector<int> remote_ends(256,8);
    std::fill_n(remote_ends.begin(),128,0);
    for(int i=0;i<8;i++) remote_ends[i+128]=i+1;
    auto ranges=load(remote_ends);
    check(hipMemset(candidate,0,8*N*sizeof(B)));
    cached_mv<N,K,false,true><<<dim3(N/8,8),128>>>(bank,remote,routes,quant,gain,candidate,N,1);
    require(host(ref,8*N)==host(candidate,8*N),"owned GEMV global ID");
    pack_tiles<<<1,256>>>(ranges,tiles);
    check(hipMemset(candidate,0,8*N*sizeof(B)));
    tile_mm<N,K,true,true>(nullptr,ranges,tiles,8,bank,quant,gain,candidate,N,0,1);
    require(host(ref,8*N)==host(candidate,8*N),"owned WMMA global ID");
    check(hipMemset(candidate,0,8*N*sizeof(B)));
    panel8<N,K><<<dim3(N/64,8),128>>>(ranges,tiles,bank,quant,gain,candidate,1,nullptr);
    require(host(ref,8*N)==host(candidate,8*N),"panel WMMA global ID");
    // All eight tokens use the same expert, in permuted activation order.
    std::fill(ends.begin(),ends.end(),8);
    auto grouped=load(ends);
    pack_tiles<<<1,256>>>(grouped,tiles);
    tile_mm<N,K,true,true>(nullptr,grouped,tiles,8,bank,quant,gain,got,N,0,0,routes);
    panel8<N,K><<<dim3(N/64,8),128>>>(grouped,tiles,bank,quant,gain,candidate,0,routes);
    require(host(got,8*N)==host(candidate,8*N),"panel WMMA token permutation");
    if constexpr(K==512) {
        check(hipMemset(candidate,0,8*N*sizeof(B)));
        vector_down8<<<dim3(64,8),256>>>(bank,remote,routes,quant,gain,candidate,1,Protected{},nullptr);
        check(hipGetLastError());
        require(host(candidate,8*N)==host(ref,8*N),"vector Down drift");
        auto sent=space.take<unsigned long long>(1);
        check(hipMemset(sent,0,sizeof(*sent)));
        check(hipMemset(candidate,0xff,8*N*sizeof(B)));
        Protected mask;
        mask.mask[4]=1u<<5;
        send_down<<<dim3(32,8),256>>>(bank,remote,routes,quant,gain,candidate,mask,sent);
        check(hipGetLastError());
        auto expected=host(ref,8*N);
        std::fill_n(expected.data()+5*N,N,B(0xffff));
        require(host(candidate,8*N)==expected && host(sent,1)[0]==7,"fused Down transmission");
        check(hipMemset(candidate,0xff,8*N*sizeof(B)));
        vector_down8<<<dim3(64,8),256>>>(bank,remote,routes,quant,gain,candidate,1,mask,sent);
        check(hipGetLastError());
        require(host(candidate,8*N)==expected && host(sent,1)[0]==14,"vector Down transmission");
        check(hipMemset(candidate,0xff,8*N*sizeof(B)));
        tiled_down<<<dim3(8,8),256>>>(bank,remote,routes,quant,gain,candidate,1,mask,sent);
        check(hipGetLastError());
        require(host(candidate,8*N)==expected && host(sent,1)[0]==21,"tiled Down transmission");
    }
    if constexpr(K==2048) {
        // Eight tokens, each with eight unsorted routes. Distinct gains make
        // incorrect indexing by sorted row or by expert visible in the result.
        constexpr int rows=64;
        std::vector<int> routes(rows),inverse(rows);
        std::vector<I> expanded(rows*K);
        std::vector<float> gains(rows*(K/128));
        for(int j=0;j<rows;j++) {
            int r=inverse[j]=(j*5+7)%rows;
            routes[j]=ids[j%8];
            std::copy_n(a.data()+j/8*K,K,expanded.data()+r*K);
            std::copy_n(xs.data()+j/8*(K/128),K/128,gains.data()+r*(K/128));
        }
        auto chosen=load(routes),order=load(inverse);
        auto input=load(expanded);
        auto scales=load(gains);
        auto full=space.take<B>(rows*N),small=space.take<B>(rows*N);
        cached_mv<N,K><<<dim3(N/8,rows),128>>>(bank,chosen,order,input,scales,full,N);
        cached_mv<N,K,true><<<dim3(N/8,rows),128>>>(bank,chosen,order,quant,gain,small,N);
        check(hipGetLastError());
        require(host(full,rows*N)==host(small,rows*N),"compact Gate/Up activation mismatch");
        // Compare the production activation ABI, peer-layout gather and
        // fused expert gate, including the exact rounded A8 bytes and gains.
        std::vector<B> up(rows*512);
        auto gu=host(full,rows*N);
        for(int r=0;r<rows;r++) std::copy_n(gu.data()+r*N+512,512,up.data()+r*512);
        auto other_up=load(up);
        auto ref_x=space.take<I>(rows*512),alt_x=space.take<I>(rows*512);
        auto ref_s=space.take<float>(rows*4),alt_s=space.take<float>(rows*4);
        check(rcptc_transform(full,ref_x,ref_s,rows,512,true,nullptr));
        auto verify=[&] {
            check(hipGetLastError());
            require(host(alt_s,rows*4)==host(ref_s,rows*4),"fused Down scales");
            require(host(alt_x,rows*512)==host(ref_x,rows*512),"fused Down activations");
        };
        join_gate<<<rows*4,128>>>(full,other_up,alt_x,alt_s);
        verify();
        check(hipMemset(alt_x,0,rows*512));
        check(hipMemset(small,0xff,rows*N*sizeof(B)));
        window_pair<<<dim3(64,rows),128>>>(bank,chosen,order,quant,gain,small,0);
        check(hipGetLastError());
        require(host(small,rows*N)==gu,"Gate/Up pair projection drift");
        window_gate<<<dim3(4,rows),128>>>(small,chosen,order,alt_x,alt_s,0);
        verify();
        check(hipMemset(alt_x,0,rows*512));
        owned_gate<<<dim3(4,rows),256>>>(bank,chosen,order,quant,gain,alt_x,alt_s,0);
        verify();
        check(hipMemset(alt_x,0,rows*512));
        vector_gate8<<<dim3(4,rows),512>>>(bank,chosen,order,quant,gain,alt_x,alt_s,0);
        check(hipGetLastError());
        verify();
        check(hipMemset(alt_x,0,rows*512));
        tiled_gate<<<dim3(4,rows),256>>>(bank,chosen,order,quant,gain,alt_x,alt_s,0);
        verify();
    }
}

template<int Rows>
void check_gdn_projection() {
    Arena arena(60<<20);
    std::mt19937 rng(1761);
    auto data=[&](int n) {
        std::vector<B> values(n);
        for(auto& a:values) a=pack_bf((int(rng()%2001)-1000)*0.001f);
        return arena.upload<B>(values.data(),n);
    };
    Matrix inz{data(12288*2048),12288,2048},ab{data(64*2048),64,2048};
    auto x=data(Rows*2048);
    auto ref=arena.take<B>(Rows*12352),got=arena.take<B>(Rows*12352);
    for(int r=0;r<Rows;r++) {
        gemv<<<12288/8,256>>>(x+r*2048,inz,ref+r*12288);
        gemv<<<64/8,256>>>(x+r*2048,ab,ref+Rows*12288+r*64);
    }
    gdn_project<Rows><<<12352/8,256>>>(x,inz,ab,got,got+Rows*12288);
    check(hipGetLastError());
    auto truth=host(ref,Rows*12352);
    require(host(got,Rows*12352)==truth,"fused GDN projections differ");
    paired_gdn<Rows><<<12352/8,128>>>(x,inz,ab,got,got+Rows*12288);
    check(hipGetLastError());
    require(host(got,Rows*12352)==truth,"paired GDN projection drift");

    Matrix qg{inz.data,8192,2048},k{inz.data+8192*2048,512,2048};
    Matrix v{k.data+512*2048,512,2048},index{v.data+512*2048,640,2048};
    qsa_inputs<Rows><<<9856/8,256>>>(x,qg,k,v,index,got,got+Rows*8192,got+Rows*8704,got+Rows*9216);
    check(hipGetLastError());
    int offset=0;
    auto actual=host(got,Rows*9856);
    if constexpr(Rows==8) {
        check(hipMemset(got,0,Rows*12352*sizeof(B)));
        quad_gdn8<<<12352/16,128>>>(x,inz,ab,got,got+Rows*12288);
        check(hipGetLastError());
        require(host(got,Rows*12352)==truth,"quad GDN projection drift");
        quad_qsa8<<<9856/16,128>>>(x,qg,k,v,index,got,got+Rows*8192,got+Rows*8704,got+Rows*9216);
        check(hipGetLastError());
        require(host(got,Rows*9856)==actual,"quad QSA projection drift");
    }
    for(int n:{8192,512,512,640}) {
        for(int r=0;r<Rows;r++) {
            auto start=truth.begin()+r*12288+offset;
            require(std::equal(start,start+n,actual.begin()+Rows*offset+r*n),"grouped QSA projection drift");
        }
        offset+=n;
    }
    Matrix out{inz.data,2048,4096};
    auto h=data(Rows*4096);
    verify_mv<Rows><<<256,256>>>(h,out,ref);
    paired_output<Rows><<<256,128>>>(h,out,got);
    check(hipGetLastError());
    require(host(got,Rows*2048)==host(ref,Rows*2048),"paired output drift");
    if constexpr(Rows==8) {
        check(hipMemset(got,0,Rows*2048*sizeof(B)));
        quad_mv8<<<2048/16,128>>>(h,out,got);
        check(hipGetLastError());
        require(host(got,Rows*2048)==host(ref,Rows*2048),"quad output drift");
    }
}

// Unfused reference from the original Direct sequence.
__global__ void scan_input(const B* z,float* rows) {
    int i=blockIdx.x*256+threadIdx.x;
    rows[i]=f(z[i/8192*12288+i%8192]);
}
__global__ void prepare_scan(const float* conv,const B* ab,const B* log_a,const B* bias,
                             float* qk,float* v,float* decay,float* beta) {
    int row=blockIdx.y, head=blockIdx.x, t=threadIdx.x;
    float a=conv[row*8192+head*128+t];
    float norm=rsqrtf(reduce(a*a)+1.e-6f);
    qk[row*4096+head*128+t]=a*norm*(head<16?0.08838834765f:1.f);
    v[row*4096+head*128+t]=conv[row*8192+4096+head*128+t];
    if(!t) {
        float d=f(ab[row*64+head])+f(bias[head]);
        decay[row*32+head]=expf(-expf(f(log_a[head]))*(d>20?d:log1pf(expf(d))));
        beta[row*32+head]=sigmoid(f(ab[row*64+32+head]));
    }
}

void check_gdn_inputs(int m,bool trial) {
    Arena space(32<<20);
    std::mt19937 rng(1999+m);
    auto bf=[&](int n) {
        std::vector<B> data(n);
        for(auto& x:data) x=pack_bf((int(rng()%4001)-2000)*0.001f);
        return space.upload<B>(data.data(),n);
    };
    auto z=bf(m*12288),ab=bf(m*64),w=bf(8192*4),log_a=bf(32),bias=bf(32);
    Step meta{1,97};
    auto step=space.upload<Step>(&meta,1);
    auto count=trial?30*conv_size*m:0;
    std::vector<float> history(2*conv_size+count);
    for(auto& x:history) x=(int(rng()%4001)-2000)*0.00077f;
    auto a=space.upload<float>(history.data(),history.size());
    auto b=space.upload<float>(history.data(),history.size());
    auto input=space.take<float>((m+3)*8192),conv=space.take<float>(m*8192);
    auto ref=space.take<float>(m*8256),got=space.take<float>(m*8256);
    save_history<1><<<96,256>>>(input,a,step,m,true);
    scan_input<<<m*32,256>>>(z,input+conv_size);
    conv4<<<m*32,256>>>(input,w,conv,1);
    if(trial) trial_history<30*conv_size><<<dim3(96,m),256>>>(input,a+2*conv_size);
    else save_history<1><<<96,256>>>(input,a,step,m,false);
    prepare_scan<<<dim3(32,m),128>>>(conv,ab,log_a,bias,ref,ref+4096*m,ref+8192*m,ref+8224*m);
    if(m<=4) gdn_inputs<true><<<64,128>>>(step,b,z,ab,w,log_a,bias,m,got,got+4096*m,
                                         got+8192*m,got+8224*m,trial?b+2*conv_size:nullptr);
    else {
        gdn_inputs<false><<<dim3(64,m),128>>>(step,b,z,ab,w,log_a,bias,m,got,got+4096*m,
                                             got+8192*m,got+8224*m,nullptr);
        gdn_tail<<<96,256>>>(step,b,z,m);
    }
    check(hipGetLastError());
    require(host(ref,m*8256)==host(got,m*8256),"fused GDN inputs differ");
    require(host(a,history.size())==host(b,history.size()),"fused GDN history differs");
}

// Every possible rollback point must have the state of the corresponding
// serial prefix. Include non-zero history to detect reads of reset buffers.
template<int Heads>
void check_commit() {
    constexpr int width=Heads*256,steps=8;
    Arena memory(24<<20);
    std::vector<float> old(conv_size),history(ple_size),fresh(steps*8192);
    std::iota(old.begin(),old.end(),1.f);
    std::iota(history.begin(),history.end(),2.f);
    std::iota(fresh.begin(),fresh.end(),-90000.f);
    std::vector<B> input(steps*30*8192);
    for(int i=0;i<steps;i++) for(int j=0;j<width;j++)
        input[i*30*8192+j]=pack_bf(float(i*8192+j+5));
    auto state=memory.take<float>(scan_size);
    auto baseline=memory.take<float>(scan_size);
    auto conv=memory.take<float>(conv_size),ple=memory.take<float>(ple_size);
    std::vector<float> log(steps*30*update_size);
    for(int i=0;i<int(log.size());i++) log[i]=float(i%37+1)/40;
    Trial trial{memory.upload<float>(log.data(),log.size()),nullptr,
                memory.upload<float>(fresh.data(),fresh.size()),true,
                memory.upload<B>(input.data(),input.size())};
    for(int keep=1;keep<=steps;keep++) {
        check(hipMemset(state,0,scan_size*sizeof(float)));
        check(hipMemset(baseline,0,scan_size*sizeof(float)));
        check(hipMemcpy(conv,old.data(),conv_size*sizeof(float),hipMemcpyHostToDevice));
        check(hipMemcpy(ple,history.data(),ple_size*sizeof(float),hipMemcpyHostToDevice));
        apply_updates<<<Heads*32,128>>>(baseline,trial.gdn,keep);
        replay_prefix<Heads><<<Heads*32+64,128>>>(state,conv,ple,trial,keep);
        check(hipGetLastError());
        require(host(state,scan_size)==host(baseline,scan_size),"combined replay changed GDN");
        auto want=old;
        for(int i=0;i<3*width;i++) {
            int t=i/width+keep;
            want[i]=t<3?old[t*width+i%width]:unpack(input[(t-3)*30*8192+i%width]);
        }
        require(host(conv,conv_size)==want,"combined convolution rollback");
        auto sequence=history;
        sequence.insert(sequence.end(),fresh.begin(),fresh.end());
        auto result=host(ple,ple_size);
        require(std::equal(result.begin(),result.end(),sequence.begin()+keep*8192),"combined PLE rollback");
    }
}

void check_trials() {
    Arena space(540<<20);
    constexpr int steps=8;
    std::mt19937 rng(825);
    auto values=[&](int count,float bias) {
        std::vector<float> x(count);
        for(auto& v:x) v=bias+(int(rng()%200)-100)*1.e-4f;
        return space.upload<float>(x.data(),x.size());
    };
    auto q=values(steps*4096,0),v=values(steps*4096,0);
    auto d=values(steps*32,0.95f),beta=values(steps*32,0.4f);
    auto state=values(scan_size,0);
    auto ref=space.take<float>(steps*4096),got=space.take<float>(steps*4096);
    auto versions=space.take<float>(steps*30*scan_size);
    auto log=space.take<float>(steps*30*update_size);
    auto shadow=space.take<float>(scan_size);
    auto replay_out=space.take<float>(steps*4096);
    auto original=host(state,scan_size);
    trial_scan<32,true><<<1024,128>>>(q,v,d,beta,state,replay_out,steps,log);
    trial_scan<<<1024,128>>>(q,v,d,beta,state,got,steps,versions);
    check(hipGetLastError());
    for(int i=0;i<steps;i++) {
        check(rcptc_gdn(q+i*4096,v+i*4096,d+i*32,beta+i*32,state,ref+i*4096,1,nullptr));
        check(hipMemcpy(shadow,original.data(),scan_size*4,hipMemcpyHostToDevice));
        apply_updates<<<1024,128>>>(shadow,log,i+1);
        require(host(shadow,scan_size)==host(state,scan_size),"GDN replay prefix differs");
        require(host(versions+i*30*scan_size,scan_size)==host(state,scan_size),"GDN trial version mismatch");
    }
    require(host(replay_out,steps*4096)==host(ref,steps*4096),"GDN replay output mismatch");
    require(host(got,steps*4096)==host(ref,steps*4096),"GDN block output mismatch");
    auto data=values(ple_size+steps*8192,0);
    auto rows=space.take<float>(steps*ple_size);
    trial_history<ple_size><<<dim3(ple_size/256,steps),256>>>(data,rows);
    for(int i=0;i<steps;i++)
        require(host(rows+i*ple_size,ple_size)==host(data+(i+1)*8192,ple_size),"PLE rollback mismatch");
}

// The full vocabulary and both shards must select the same global ID.
// Cover ties across devices, the final column and invalid logits.
void check_vocabulary() {
    Arena space(12<<20);
    constexpr int m=4,n=vocab_size/2;
    std::vector<B> all(m*vocab_size,pack_bf(-3.f));
    all[5]=all[n+1]=all[63]=pack_bf(1.f);
    all[2*vocab_size-1]=pack_bf(9.f);
    all[2*vocab_size+n]=pack_bf(4.f);
    all[3*vocab_size+n+9]=pack_bf(INFINITY);
    auto blocks=space.take<Candidate>(m*vocab_groups);
    auto winners=space.take<Candidate>(m);
    auto output=space.take<int>(m);
    auto full=space.upload<B>(all.data(),all.size());
    vocab_blocks<<<dim3(vocab_groups,m),256>>>(full,blocks,0);
    top_token<vocab_groups><<<m,256>>>(blocks,nullptr,nullptr,output);
    const std::vector<int> expected{5,vocab_size-1,n,-1};
    require(host(output,m)==expected,"full vocabulary winner");
    for(bool striped:{false,true}) {
        for(int rank:{1,0}) {
            std::vector<B> shard(m*n);
            for(int i=0;i<m;i++) for(int j=0;j<n;j++) {
                int logical=striped?vocab_address(rank*n+j):rank*n+j;
                if(striped) require(vocab_address(logical)==rank*n+j,"non-invertible vocabulary");
                shard[i*n+j]=all[i*vocab_size+logical];
            }
            auto values=space.upload<B>(shard.data(),shard.size());
            vocab_blocks<<<dim3(shard_groups,m),256>>>(values,blocks,rank*n,striped);
            if(rank) top_token<shard_groups><<<m,256>>>(blocks,nullptr,winners,nullptr);
            else top_token<shard_groups><<<m,256>>>(blocks,winners,nullptr,output);
        }
        check(hipGetLastError());
        require(host(output,m)==expected,"sharded vocabulary winner");
    }
    std::vector<B> table(2*96*2048);
    for(int i=0;i<192;i++) std::fill_n(table.data()+i*2048,2048,B(i));
    auto matrix=space.upload<B>(table.data(),table.size());
    swap_strips(matrix,96);
    auto split=host(matrix,table.size());
    for(int i=0;i<192;i++) require(split[i*2048]==vocab_address(i,96),"stripe moved wrong row");
    swap_strips(matrix,96);
    require(host(matrix,table.size())==table,"stripe round trip");
}

// A winning logit and every BF16 tie must survive pruning. Check each
// surviving value against the original GEMV, not a quantized reference.
void check_heads() {
    constexpr int n=1280,k=2048,m=8;
    Arena space(16<<20);
    std::mt19937 rng(54321);
    std::vector<B> weights(n*k),rows(m*k);
    for(auto& v:weights) v=pack_bf((int(rng()%201)-100)*0.003f);
    for(auto& v:rows) v=pack_bf((int(rng()%201)-100)*0.005f);
    std::copy_n(weights.data(),k,weights.data()+(n-1)*k);
    std::copy_n(weights.data(),k,rows.data());
    std::fill_n(rows.data()+k,k,0);
    Matrix lm{space.upload<B>(weights.data(),weights.size()),n,k};
    auto x=space.upload<B>(rows.data(),rows.size());
    auto ref=space.take<B>(m*n),out=space.take<B>(m*n);
    ExactScreen screen(lm,false),tiled(lm,true,false),paired(lm,true,true);
    verify_mv<8><<<n/8,256>>>(x,lm,ref);
    screen.project(nullptr,x,lm,out,m);
    auto exact=host(ref,n*m),got=host(out,n*m);
    int skipped=0;
    for(int r=0;r<m;r++) {
        auto first=exact.begin()+r*n;
        auto best=*std::max_element(first,first+n,[](B a,B b){return unpack(a)<unpack(b);});
        for(int c=0;c<n;c++) {
            int i=r*n+c;
            if(got[i]==exact[i]) continue;
            require(unpack(got[i])==-INFINITY && unpack(exact[i])<unpack(best),"unsafe target pruning");
            ++skipped;
        }
    }
    require(skipped>0,"head screen skipped no logits");
    require(tiled.tiled && !screen.tiled && tiled.weight_bytes==screen.weight_bytes,"screen storage");
    for(int count:{1,2,3,4,6,8}) {
        screen.project(nullptr,x,lm,out,count);
        auto narrow=host(out,n*count);
        require(std::equal(narrow.begin(),narrow.end(),got.begin()),"screen width changes candidates");
        tiled.project(nullptr,x,lm,out,count);
        require(host(screen.lower,n*count)==host(tiled.lower,n*count),"WMMA lower bounds");
        require(host(out,n*count)==narrow,"WMMA exact screening");
        auto blocks=space.take<Candidate>(n/256*count);
        vocab_blocks<<<dim3(n/256,count),256>>>(out,blocks,123904);
        auto reference=host(blocks,n/256*count);
        paired.project(nullptr,x,lm,out,count);
        auto refined=host(out,n*count);
        for(int r=0;r<count;r++) {
            auto first=exact.begin()+r*n;
            auto best=*std::max_element(first,first+n,[](B a,B b){return unpack(a)<unpack(b);});
            for(int c=0;c<n;c++) {
                int i=r*n+c;
                require(refined[i]==exact[i] ||
                        (unpack(refined[i])==-INFINITY && unpack(exact[i])<unpack(best)),
                        "residual refinement changed a logit or pruned a winner");
            }
        }
        // Tighter bounds can change losing blocks. Compare each reduction to
        // its own materialized logits after checking all global ties above.
        vocab_blocks<<<dim3(n/256,count),256>>>(out,blocks,123904);
        auto precise=host(blocks,n/256*count);
        for(ExactScreen* index:{&screen,&tiled,&paired}) {
            const auto& expected=index==&paired ? precise : reference;
            screen_blocks(nullptr,*index,x,lm,out,blocks,count,123904);
            auto compact=host(blocks,n/256*count);
            for(size_t j=0;j<expected.size();j++)
                require(compact[j].value==expected[j].value && compact[j].id==expected[j].id,
                        "fused target screen changed winner or tie");
        }
    }
    // Alternating exact multiples of the group scale exercise both signs
    // and nibble lanes. All-one activations quantize exactly to 127.
    for(int j=0;j<n*k;j++) weights[j]=pack_bf(float((j%128+j/k)%15-7));
    std::fill(rows.begin(),rows.end(),pack_bf(1.f));
    check(hipMemcpy(lm.data,weights.data(),weights.size()*sizeof(B),hipMemcpyHostToDevice));
    check(hipMemcpy(x,rows.data(),rows.size()*sizeof(B),hipMemcpyHostToDevice));
    ProposalHead head(lm,nullptr);
    Math op(nullptr,space);
    for(int count:{1,3,5,7}) {
        auto values=host(head.project(op,x,count),count*n);
        for(int c=0;c<n;c++) {
            int sum=0;
            for(int i=0;i<k;i++) sum+=int(unpack(weights[c*k+i]));
            for(int r=0;r<count;r++) require(values[r*n+c]==pack_bf(float(sum)),"Q4 proposal dot differs");
        }
    }
    // All four 2-bit levels in non-symmetric order with different group
    // gains. Leave the first column zero to test the degenerate codebook.
    for(int j=0;j<n*k;j++) {
        int q=2*int(rng()%4)-3;
        weights[j]=pack_bf(j<k?0.f:float(q*(1+j/128%3)));
    }
    for(int j=0;j<m*k;j++) rows[j]=pack_bf((j*7+j/k)%3?-1.f:1.f);
    check(hipMemcpy(lm.data,weights.data(),weights.size()*sizeof(B),hipMemcpyHostToDevice));
    check(hipMemcpy(x,rows.data(),rows.size()*sizeof(B),hipMemcpyHostToDevice));
    ProposalHead two(lm,nullptr,true);
    require(two.storage.used<head.storage.used,"W2 allocation");
    for(int count:{1,3,5,7}) {
        auto values=host(two.project(op,x,count),count*n);
        for(int r=0;r<count;r++) for(int c=0;c<n;c++) {
            int sum=0;
            for(int i=0;i<k;i++) sum+=int(unpack(weights[c*k+i])*unpack(rows[r*k+i]));
            require(values[r*n+c]==pack_bf(float(sum)),"W2 proposal dot differs");
        }
    }
}

template<int Rows>
void check_shared_branch() {
    Arena a(16<<20);
    std::mt19937 rng(6+Rows);
    auto data=[&](int n) {
        std::vector<B> x(n);
        for(auto& v:x) v=pack_bf((int(rng()%200)-100)*0.001f);
        return a.upload<B>(x.data(),n);
    };
    Matrix gu{data(1024*2048),1024,2048},scalar{data(2048),1,2048},down{data(2048*512),2048,512};
    B *input=data(Rows*2048),*pair=a.take<B>(Rows*1024),*ref=a.take<B>(Rows*512),*bias=a.take<B>(Rows);
    B *act=a.take<B>(Rows*512),*gate=a.take<B>(Rows);
    verify_mv<Rows><<<128,256>>>(input,gu,pair);
    gated<<<dim3(2,Rows),256>>>(pair,ref,nullptr,0);
    verify_mv<Rows><<<1,256>>>(input,scalar,bias);
    shared_expand<Rows><<<129,128>>>(input,gu,scalar,act,gate);
    check(hipGetLastError());
    require(host(ref,Rows*512)==host(act,Rows*512),"shared Gate/Up");
    require(host(gate,Rows)==host(bias,Rows),"shared scalar gate");
    auto logits=data(Rows*256);
    auto ids=a.take<int>(Rows*8),order=a.take<int>(Rows*8);
    auto weights=a.take<float>(Rows*8);
    route<<<Rows,256>>>(logits,ids,weights,order);
    auto identity=host(order,Rows*8);
    for(int j=0;j<Rows*8;j++) require(identity[j]==j,"direct router order");
    auto shared=a.take<B>(Rows*2048);
    auto local=data(Rows*8*2048),other=data(Rows*8*2048);
    auto base=a.take<float>(Rows*2048),out=a.take<float>(Rows*2048);
    Protected fallback;
    fallback.mask[5]=0xffffffffu;
    verify_mv<Rows><<<256,256>>>(ref,down,shared);
    for(B* remote:{other,static_cast<B*>(nullptr)}) {
        combine_owned<false><<<Rows*8,256>>>(local,remote,ids,order,weights,shared,bias,base,fallback,nullptr,nullptr);
        shared_merge<Rows><<<256,256>>>(act,down,local,remote,ids,order,weights,gate,
                                        out,fallback,nullptr,nullptr);
        check(hipGetLastError());
        require(host(base,Rows*2048)==host(out,Rows*2048),"shared Down route reduction");
    }
}

void check_ownership() {
    require(ownership_map("",false)==std::string(40,'0'),"ownership default");
    require(ownership_map("",true)==std::string(40,'1'),"global parity");
    auto layout=std::string(39,'1')+"0";
    require(ownership_map(layout,false)==layout,"mixed ownership");
    for(auto bad:{" ", "1101", "111111111111111111111111111111111111111x"}) {
        bool failed=false;
        try {ownership_map(bad,false);} catch(const std::exception&) {failed=true;}
        require(failed,"bad expert map");
    }
    Arena pool(1<<20);
    std::vector<int> ids(64);
    for(int i=0;i<64;i++) ids[i]=i<48?128+i:i;
    auto data=pool.upload<int>(ids.data(),64);
    auto counters=pool.take<unsigned long long>(6);
    check(hipMemset(counters,0,6*sizeof(unsigned long long)));
    Protected mask;
    mask.mask[4]=2; // ID 129 is always a local override.
    route_load<<<1,64>>>(data,mask,counters);
    route_load<<<1,64>>>(data,mask,counters+3,true);
    require(host(counters,6)==std::vector<unsigned long long>{1,47,30,1,31,2},
            "ownership count includes protected expert");
}

// Exercise the captured producer, event ordering, worker consumption and
// packet reuse on two streams. Physical peer access needs separate TP2 runs.
void check_published_graph() {
    Arena pool(1<<20);
    Stream main;
    Loopback peer;
    auto x=pool.take<B>(8*2048);
    auto ids=pool.take<int>(64),order=pool.take<int>(64);
    auto scales=pool.take<float>(128);
    auto buf=pool.take<I>(8*2048);
    auto poison=pool.take<I>(32768);
    peer.packet=pool.take<int>(8192);
    auto mirror=reinterpret_cast<U*>(peer.packet);
    auto src=mirror+(reinterpret_cast<U*>(buf)-reinterpret_cast<U*>(ids));
    auto snapshot=pool.take<I>(8*2048),received=pool.take<I>(8*2048);
    check(hipMemset(poison,0,32768));
    check(hipMemset(ids,0,64*sizeof(int)));
    check(hipMemset(order,0,64*sizeof(int)));
    Graph plan;
    Graph::Builder build(plan,main.s);
    publish_inputs<<<128,128,0,main.s>>>(x,buf,scales,ids,order,nullptr,64,mirror);
    build.issue({poison,snapshot,received,32768,16384,false,true},[&](DeviceGraph& remote) {
        Capture capture;
        capture.begin(peer.stream.s);
        check(hipMemcpyAsync(snapshot,src,16384,hipMemcpyDeviceToDevice,peer.stream.s));
        capture.finish(remote);
    });
    graph_add<<<1,1,0,main.s>>>(ids,order,1);
    build.join();
    graph_add<<<1,1,0,main.s>>>(order,ids,1);
    build.finish();
    std::vector<B> input(8*2048);
    for(int step=0;step<8;step++) {
        for(int i=0;i<8*2048;i++) input[i]=pack_bf(float((i*17+step*19)%89-44));
        check(hipMemcpy(x,input.data(),16384*sizeof(B),hipMemcpyHostToDevice));
        plan.replay(main.s,&peer,nullptr);
        main.wait();
        require(host(buf,16384)==host(received,16384) && host(peer.packet,1)[0]==2*step,
                "publication ordering or stale worker input");
    }
}

void check_publication() {
    Arena pool(1<<20);
    for(int m:{1,2,4,8}) for(bool sorted:{true,false}) {
        Mark reset(pool);
        int n=m*8;
        std::vector<B> a(m*2048),logits(m*256);
        for(int i=0;i<m*2048;i++) a[i]=pack_bf(float((i*37)%113-56)*.014f);
        for(int i=0;i<m*256;i++) logits[i]=pack_bf((i*31%67)*.1f);
        auto x=pool.upload<B>(a.data(),a.size());
        auto z=pool.upload<B>(logits.data(),logits.size());
        auto ids=pool.take<int>(n),order=pool.take<int>(n);
        auto ends=sorted?pool.take<int>(256):nullptr;
        auto scales=pool.take<float>(m*16);
        auto buf=pool.take<I>(m*2048);
        auto output=pool.take<U>(32768);
        auto gate=pool.take<float>(n);
        auto ref=pool.take<I>(m*2048);
        auto gain=pool.take<float>(m*16);
        check(rcptc_transform(x,ref,gain,m,2048,false,nullptr));
        route<<<m,256>>>(z,ids,gate,order);
        auto base=host(ids,n);
        auto weights=host(gate,n);
        route<<<m,256>>>(z,ids,gate,order,true);
        if(sorted) bin_routes<<<1,256>>>(ids,ends,order,n);
        publish_inputs<<<m*16,128>>>(x,buf,scales,ids,order,ends,n,output);
        check(hipGetLastError());
        for(int& e:base) e=stripe_expert(e);
        require(host(ids,n)==base && host(gate,n)==weights,"expert permutation");
        auto check_field=[&](auto src,int length) {
            auto off=reinterpret_cast<U*>(src)-reinterpret_cast<U*>(ids);
            require(host(src,length)==host(reinterpret_cast<decltype(src)>(output+off),length),
                    "incomplete expert packet");
        };
        check_field(ids,n);check_field(order,n);check_field(buf,m*2048);check_field(scales,m*16);
        if(ends) check_field(ends,256);
        require(host(buf,m*2048)==host(ref,m*2048) && host(scales,m*16)==host(gain,m*16),
                "pushed FWHT drift");
    }
}
void check_replies() {
    Arena space(4<<20);
    constexpr int count=64;
    std::vector<B> data(count*2048);
    std::iota(data.begin(),data.end(),B(1));
    auto src=space.upload<B>(data.data(),data.size());
    auto dst=space.take<B>(data.size());
    auto total=space.take<unsigned long long>(1);
    auto ids=space.take<int>(count),index=space.take<int>(count);
    Protected fallback;
    fallback.mask[4]=1;
    fallback.mask[7]=1u<<31;
    Stream stream;
    check(hipMemsetAsync(total,0,sizeof(*total),stream.s));
    Capture capture;
    DeviceGraph graph;
    capture.begin(stream.s);
    return_experts<<<count,256,0,stream.s>>>(ids,index,fallback,src,dst,total);
    capture.finish(graph);
    unsigned long long sent=0;
    for(int pattern:{0,1,2,3}) {
        std::vector<int> e(count),order(count);
        std::vector<B> expected(data.size(),0xffff);
        for(int i=0;i<count;i++) {
            e[i]=pattern==0?127:pattern==1?129:pattern==2?(i%2?255:128):(i*73)%256;
            order[i]=(37*i+9)%count;
            if(e[i]>128 && e[i]<255) {
                int at=order[i]*2048;
                std::copy_n(data.data()+at,2048,expected.data()+at);
                ++sent;
            }
        }
        check(hipMemcpyAsync(ids,e.data(),count*sizeof(int),hipMemcpyHostToDevice,stream.s));
        check(hipMemcpyAsync(index,order.data(),count*sizeof(int),hipMemcpyHostToDevice,stream.s));
        check(hipMemsetAsync(dst,255,data.size()*sizeof(B),stream.s));
        graph.launch(stream.s);
        stream.wait();
        require(host(total,1)[0]==sent,"sparse graph reply counter");
        require(host(dst,expected.size())==expected,"skipped or overwritten expert reply");
    }
}

void check_join() {
    constexpr int m=8,dim=2048;
    Arena a(12<<20);
    std::mt19937 rng(127);
    auto data=[&](int n) {
        std::vector<B> x(n);
        for(auto& v:x) v=pack_bf((int(rng()%200)-100)*0.01f);
        return a.upload<B>(x.data(),n);
    };
    auto h=data(m*8192),fused=data(m*8192),w=data(8192),g=data(m*4);
    auto clone=[&] {check(hipMemcpy(fused,h,m*8192*sizeof(B),hipMemcpyDeviceToDevice));};
    clone();
    auto v=data(m*dim);
    auto x=data(m*8192),y=data(m*8192);
    auto z=a.take<float>(m*8192),u=a.take<float>(m*8192);
    auto original=data(m*8192);
    check(hipMemcpy(original,h,m*8192*sizeof(B),hipMemcpyDeviceToDevice));
    inject<<<m*32,256>>>(h,g,v);
    norm_hc<<<m*4,256>>>(h,w,x,z);
    auto cached=data(m*8192);
    check(hipMemcpy(cached,fused,m*8192*sizeof(B),hipMemcpyDeviceToDevice));
    norm_hc<<<m*4,256>>>(fused,w,y,u,fused,g,v);
    require(host(h,m*8192)==host(fused,m*8192) && host(x,m*8192)==host(y,m*8192)
            && host(z,m*8192)==host(u,m*8192),"HC inject/norm drift");
    norm_hc<true><<<m*4,256>>>(cached,w,y,u,cached,g,v);
    require(host(h,m*8192)==host(cached,m*8192),"HC cached residual");
    require(host(h,m*8192)==host(fused,m*8192) && host(x,m*8192)==host(y,m*8192)
            && host(z,m*8192)==host(u,m*8192),"HC cached norm drift");
    auto q=a.take<I>(m*8192),expected=a.take<I>(m*8192);
    auto gain=a.take<float>(m),target=a.take<float>(m);
    quantize_rows<<<m,256>>>(x,expected,target,8192);
    hc_norm_pack<<<m,256>>>(original,w,y,u,q,gain,original,g,v);
    require(host(h,m*8192)==host(original,m*8192) && host(x,m*8192)==host(y,m*8192) &&
            host(z,m*8192)==host(u,m*8192) && host(q,m*8192)==host(expected,m*8192) &&
            host(gain,m)==host(target,m),"HC packed norm drift");
    Matrix down{data(256*8192),256,8192};
    auto quant=quantize_dense({&down});
    auto scalar=a.take<B>(m*256),tiled=a.take<B>(m*256);
    dense_i8<m><<<32,256>>>(down,scalar,q,gain);
    hc_packed_mm<<<dim3(4,1),128>>>(down,q,gain,tiled,m);
    require(host(scalar,m*256)==host(tiled,m*256),"HC int8 WMMA drift");
    std::vector<int> ids(m*8),inverse(m*8);
    std::vector<float> gates(m*8);
    for(int i=0;i<m*8;i++) {
        ids[i]=i*3;
        inverse[i]=(i*5)%64;
        gates[i]=float(1+i%8)/36;
    }
    auto e=a.upload<int>(ids.data(),m*8),order=a.upload<int>(inverse.data(),m*8);
    auto gate=a.upload<float>(gates.data(),m*8);
    auto shared=data(m*dim),bias=data(m),local=data(m*8*dim),remote=data(m*8*dim);
    auto ref=a.take<float>(m*dim);
    Protected protect;
    protect.mask[6/32]|=1u<<(6%32);
    protect.mask[150/32]|=1u<<(150%32);
    auto l=host(local,m*8*dim),r=host(remote,m*8*dim);
    for(bool split:{false,true}) {
        auto full=l;
        for(int j=0;j<m*8;j++) if(ids[j]!=6 && ids[j]!=150) {
            int at=inverse[j]*dim;
            if(split) std::copy_n(r.data()+at/2,1024,full.data()+at+1024);
            else if(ids[j]>=128) std::copy_n(r.data()+at,dim,full.data()+at);
        }
        clone();
        auto route=a.upload<B>(full.data(),full.size());
        combine_experts<<<m*8,256>>>(route,order,gate,shared,bias,ref);
        inject<<<m*32,256>>>(h,g,ref);
        if(split) combine_owned<true><<<m*8,256>>>(local,remote,e,order,gate,shared,bias,nullptr,protect,fused,g);
        else combine_owned<false><<<m*8,256>>>(local,remote,e,order,gate,shared,bias,nullptr,protect,fused,g);
        require(host(h,m*8192)==host(fused,m*8192),"fused peer/HC reduction differs");
    }
}

template<int Rows>
void check_hc() {
    Arena space(12<<20);
    std::mt19937 gen(1234+Rows);
    auto data=[&](int n) {
        std::vector<B> v(n);
        for(auto& x:v) x=pack_bf((int(gen()%8192)-4096)*0.0001f);
        return space.upload<B>(v.data(),v.size());
    };
    Matrix down{data(256*8192),256,8192},inject{data(4*8192),4,8192};
    auto x=data(Rows*8192);
    auto ref=space.take<B>(Rows*256);
    auto ref_gate=space.take<B>(Rows*4);
    auto compare=[&](Matrix w,B* out) {
        if constexpr(Rows==1) gemv<<<(w.n+7)/8,256>>>(x,w,out);
        else verify_mv<Rows><<<(w.n+7)/8,256>>>(x,w,out);
    };
    compare(down,ref);
    silu_quarter<<<Rows,256>>>(ref);
    compare(inject,ref_gate);
    auto y=space.take<B>(Rows*256);
    auto gate=space.take<B>(Rows*4);
    hc_project<Rows><<<65,128>>>(x,down.data,inject.data,y,gate);
    check(hipGetLastError());
    require(host(y,Rows*256)==host(ref,Rows*256),"fused HC SiLU drift");
    require(host(gate,Rows*4)==host(ref_gate,Rows*4),"fused HC injection drift");
    Matrix up{data(8192*256),8192,256};
    auto mix=space.take<B>(Rows*8192);
    auto baseline=space.take<B>(Rows*2048);
    auto got=space.take<B>(Rows*2048);
    std::vector<float> z(Rows*8192);
    for(auto& v:z) v=(int(gen()%8192)-4096)*0.001f;
    auto channels=space.upload<float>(z.data(),z.size());
    verify_mv<Rows><<<1024,256>>>(y,up,mix);
    collapse<<<Rows*8,256>>>(channels,mix,baseline);
    hc_finish<Rows><<<256,256>>>(y,up.data,channels,got);
    check(hipGetLastError());
    require(host(got,Rows*2048)==host(baseline,Rows*2048),"HC up/collapse drift");
    hc_project<Rows><<<260,32>>>(x,down.data,inject.data,y,gate);
    hc_parallel<Rows><<<1024,256>>>(y,up.data,channels,got);
    check(hipGetLastError());
    require(host(y,Rows*256)==host(ref,Rows*256),"wave HC projection drift");
    require(host(gate,Rows*4)==host(ref_gate,Rows*4),"wave HC injection drift");
    require(host(got,Rows*2048)==host(baseline,Rows*2048),"parallel HC collapse drift");
}

void check_i8() {
    Arena space(1<<20);
    constexpr int k=8192,n=9;
    std::mt19937 rng(101);
    std::vector<B> x(4*k),w(n*k);
    // Exactly representable scales. Include zero rows and signed extrema.
    for(int i=k;i<4*k;i++) x[i]=pack_bf(i<2*k?127.f:float(int(rng()%255)-127));
    for(int i=k;i<n*k;i++) w[i]=pack_bf(i<2*k?-127.f:float(int(rng()%255)-127));
    Matrix a{space.upload<B>(w.data(),w.size()),n,k};
    auto storage=quantize_dense({&a});
    auto input=space.upload<B>(x.data(),x.size());
    auto result=space.take<B>(4*n);
    for(int rows=1;rows<=4;rows++) {
        linear_i8(nullptr,input,a,result,rows);
        check(hipGetLastError());
        auto got=host(result,rows*n);
        for(int r=0;r<rows;r++) for(int j=0;j<n;j++) {
            int acc=0;
            for(int i=0;i<k;i++) acc+=int(unpack(x[r*k+i]))*int(unpack(w[j*k+i]));
            require(got[r*n+j]==pack_bf(float(acc)),"W8A8 dot mismatch");
        }
    }
}

// Cross the sparse cutoff, a non-contiguous page boundary and the end
// of a partial eight-query tile. Masked scores must remain untouched.
void check_index_scores() {
    Arena space(4<<20);
    std::mt19937 rng(382);
    constexpr int m=15,pos=2045,stride=640;
    std::vector<KVPage> pages(9);
    auto sample=[&] {return float(int(rng()%4096)-2048)/1024.f;};
    for(auto& page:pages)
        for(auto& k:page.index)
            for(auto& v:k) v=pack_bf(sample());
    int map[]={8,0,1,2,3,4,5,6,7};
    Step step{0,pos};
    KV cache{space.upload<KVPage>(pages.data(),pages.size()),space.upload<int>(map,9),
             space.upload<Step>(&step,1),nullptr,9};
    std::vector<float> q(m*512),reference(m*stride,-1.f);
    for(auto& v:q) v=sample();
    auto query=space.upload<float>(q.data(),q.size());
    auto single=space.upload<float>(reference.data(),reference.size());
    auto tile=space.upload<float>(reference.data(),reference.size());
    index_scores<1><<<dim3(stride/128,m),128>>>(cache,query,single,stride,m);
    index_scores<8><<<dim3(stride/128,(m+7)/8),128>>>(cache,query,tile,stride,m);
    check(hipGetLastError());
    for(int r=0;r<m;r++) {
        int count=(pos+r+1)/4;
        if(count<=512) continue;
        for(int group=0;group<count;group++) {
            const auto& key=pages[map[group/64]].index[group%64];
            float sums[4]{};
            for(int h=0;h<4;h++) {
                for(int i=0;i<128;i++)
                    sums[h]=std::fma(q[r*512+h*128+i],unpack(key[i]),sums[h]);
                sums[h]=std::max(sums[h],0.f);
            }
            reference[r*stride+group]=(sums[0]+sums[1])+(sums[2]+sums[3]);
        }
    }
    require(host(single,m*stride)==reference,"single-row index mismatch");
    auto page=space.upload<float>(std::vector<float>(m*stride,-1.f).data(),m*stride);
    paged_scores<<<dim3(stride/64,(m+15)/16),256>>>(cache,query,page,stride,m);
    check(hipGetLastError());
    require(host(page,m*stride)==reference,"page-tiled score mismatch");
    require(host(tile,m*stride)==reference,"tiled index mismatch");
}

// A non-contiguous map, a page transition, complete groups and partial
// tails ensure that a shared key never crosses head or position boundaries.
void check_shared_keys() {
    Arena space(12<<20);
    constexpr int m=4;
    std::mt19937 gen(927);
    std::vector<KVPage> pages(9);
    for(auto& page:pages) for(auto& kv:page.kv) for(auto& v:kv) {
        for(int i=0;i<256;i++) v[i]=U(gen());
        v[256]=v[258]=0;
        v[257]=v[259]=U(0x30+gen()%10);
    }
    std::vector<int> map{1,3,5,7,0,2,4,6,8};
    std::vector<B> q(m*4096);
    for(auto& x:q) x=pack_bf((int(gen()%2048)-1024)*0.001f);
    auto query=space.upload<B>(q.data(),q.size());
    Step step{0,2047};
    KV cache{space.upload<KVPage>(pages.data(),pages.size()),
             space.upload<int>(map.data(),map.size()),space.upload<Step>(&step,1),nullptr,9};
    std::vector<int> index(m*window);
    for(int r=0;r<m;r++) for(int i=0;i<2048+r;i++)
        index[r*window+i]=i<2048?(511-i/4)*4+i%4:i;
    auto ids=space.upload<int>(index.data(),index.size());
    int size=m*16*window;
    auto reference=space.take<float>(size);
    auto shared=space.take<float>(size);
    for(auto p:{reference,shared}) check(hipMemset(p,0xff,size*sizeof(float)));
    attention_scores<1><<<dim3(257,m,16),256>>>(cache,ids,query,reference);
    attention_scores<8><<<dim3(257,m,2),256>>>(cache,ids,query,shared);
    check(hipGetLastError());
    auto a=host(reference,size),b=host(shared,size);
    require(!std::memcmp(a.data(),b.data(),size*sizeof(float)),"grouped query score mismatch");
    softmax<<<16*m,256>>>(cache,reference);
    local_softmax<<<16*m,256>>>(cache,shared);
    check(hipGetLastError());
    a=host(reference,size);b=host(shared,size);
    require(!std::memcmp(a.data(),b.data(),size*sizeof(float)),"local QSA softmax drift");
    int n=m*16*slices*256;
    auto ref=space.take<float>(n);
    auto val=space.take<float>(n);
    for(auto p:{ref,val}) check(hipMemset(p,0xff,n*sizeof(float)));
    attend_values<4><<<dim3(slices,m,4),128>>>(cache,ids,reference,ref);
    attend_values<8><<<dim3(slices,m,2),128>>>(cache,ids,reference,val);
    check(hipGetLastError());
    a=host(ref,n);b=host(val,n);
    require(!std::memcmp(a.data(),b.data(),n*sizeof(float)),"grouped value mismatch");
    auto matches=space.take<int>(m*match_stride);
    auto gates=space.take<B>(m*8192),lhs=space.take<B>(m*4096),rhs=space.take<B>(m*4096);
    check(hipMemset(gates,0,m*8192*sizeof(B)));
    for(int pos:{1,62,2046,2047,2050,2180}) for(int rows:{3,4}) {
        step.pos=pos;
        check(hipMemcpy(const_cast<Step*>(cache.step),&step,sizeof(step),hipMemcpyHostToDevice));
        for(int r=0;r<rows;r++) {
            int visible=pos+r+1,groups=std::min(512,visible/4);
            for(int j=0;j<groups;j++) {
                int id=r==1?(j+7)%groups:j;
                if(r==1 && j==0 && visible>=2052) id=512;
                for(int d=0;d<4;d++) index[r*window+j*4+d]=id*4+d;
            }
            for(int k=0;k<visible%4;k++) index[r*window+groups*4+k]=visible/4*4+k;
        }
        check(hipMemcpy(ids,index.data(),index.size()*sizeof(int),hipMemcpyHostToDevice));
        for(auto p:{reference,shared}) check(hipMemset(p,0xff,size*sizeof(float)));
        for(auto p:{ref,val}) check(hipMemset(p,0xff,n*sizeof(float)));
        reduce_attention(nullptr,cache,ids,query,gates,reference,ref,lhs,window,rows,0,16,false);
        reduce_attention(nullptr,cache,ids,query,gates,shared,val,rhs,window,rows,0,16,false,matches);
        check(hipGetLastError());
        auto la=host(reference,size),lb=host(shared,size);
        auto va=host(ref,n),vb=host(val,n);
        require(!std::memcmp(la.data(),lb.data(),size*sizeof(float)) &&
                !std::memcmp(va.data(),vb.data(),n*sizeof(float)) &&
                host(lhs,rows*4096)==host(rhs,rows*4096),"paired QSA drift");
    }
}

// Tie order, final partial vocabulary tile and a context-dependent walk.
void check_path() {
    // The more likely first token leaves 16 equiprobable choices. The
    // second choice leads to an almost certain continuation.
    Arena arena(1<<20);
    std::vector<float> scores(7*16*16,-100.f);
    std::vector<Candidate> words(7*16);
    for(int i=0;i<7*16;i++) words[i]={0.f,15-i%16};
    scores[0]=0.1f;
    scores[1]=0.f;
    for(int j=0;j<16;j++) scores[256+j]=0;
    scores[256+16+3]=0;
    for(int r=2;r<7;r++) scores[r*256+(r==2?3:4)*16+4]=0;
    auto table=arena.upload<float>(scores.data(),scores.size());
    auto choices=arena.upload<Candidate>(words.data(),words.size());
    auto ids=arena.take<int>(14);
    for(int n:{1,2,3,7}) {
        df::choose_path<<<1,256>>>(choices,table,ids,n,true);
        check(hipGetLastError());
        auto got=host(ids,2*n);
        require(got[0]==(n==1?15:14),"expected prefix decision");
        require(std::abs(got[n]-int(65535/(1+std::exp(n==1?-0.1:0.1))))<=1,"path probability");
        for(int r=1;r<n;r++) require(got[r]==(r==1?12:11) && got[n+r]==65535,"path link");
    }
    check(hipMemset(table,0,scores.size()*sizeof(float)));
    df::choose_path<<<1,256>>>(choices,table,ids,7,false);
    check(hipGetLastError());
    require(host(ids,7)==std::vector<int>(7,0),"unstable path tie");
}
void check_selector() {
    Arena space(8<<20);
    std::vector<B> logits(vocab_size,pack_bf(-4.f));
    for(int i=0;i<20;i++) logits[i*1024]=pack_bf(4.f);
    logits.back()=pack_bf(5.f);
    auto input=space.upload<B>(logits.data(),logits.size());
    auto partial=space.take<Candidate>(df::groups*16);
    auto output=space.take<Candidate>(16);
    df::shortlist<false><<<df::groups,256>>>(input,partial,output);
    df::shortlist<true><<<1,256>>>(nullptr,partial,output);
    auto best=host(output,16);
    require(best[0].id==vocab_size-1,"missing last draft token");
    for(int j=1;j<16;j++) require(best[j].id==(j-1)*1024,"unstable shortlist");
    std::vector<Candidate> choices(7*16);
    for(int i=0;i<112;i++) choices[i]={float(-(i%16)),i%16};
    std::vector<B> pred(16*256),succ(16*256),hp(7*256,pack_bf(1));
    pred[0]=pack_bf(2);
    pred[256]=pack_bf(-2);
    succ[256]=pack_bf(1);
    int anchor=0;
    auto drafts=space.take<int>(14);
    auto token=space.upload<int>(&anchor,1);
    auto candidates=space.upload<Candidate>(choices.data(),choices.size());
    auto before=space.upload<B>(pred.data(),pred.size());
    auto after=space.upload<B>(succ.data(),succ.size());
    auto weights=space.upload<B>(hp.data(),hp.size());
    df::walk<<<1,512>>>(token,candidates,weights,before,after,drafts);
    check(hipGetLastError());
    auto expected=host(drafts,7);
    require(expected==std::vector<int>{1,0,1,0,1,0,1},"selector predecessor lost");
    auto matrix=space.take<float>(7*16*16);
    df::transitions<<<dim3(16,7),512>>>(token,candidates,weights,before,after,matrix);
    check(hipGetLastError());
    auto edge_scores=host(matrix,7*16*16);
    require(edge_scores[1]==1 && edge_scores[256+16+1]==-3 && edge_scores[512+2*16+1]==-1,"selector edge_scores");
    // The first hint wins. The second is outside the shortlist.
    // After that miss, the fourth hint must not affect the walk.
    int phrase[]={0,31,0,0};
    auto hints=space.upload<int>(phrase,4);
    df::walk<<<1,512>>>(token,candidates,weights,before,after,drafts,4,false,hints);
    check(hipGetLastError());
    require(host(drafts,4)==std::vector<int>{0,1,0,1},"hint predecessor or divergence");
    for(int count:{1,3,7}) {
        df::walk<<<1,512>>>(token,candidates,weights,before,after,drafts,count,true);
        check(hipGetLastError());
        auto values=host(drafts,2*count);
        require(std::equal(values.begin(),values.begin()+count,expected.begin()),"confidence changed drafts");
        for(int i=0;i<count;i++) {
            double mass=0;
            for(int j=0;j<16;j++) mass+=std::exp(-j+(j==1?(i%2?-2:2):0)-(i%2?0:1));
            require(std::abs(values[i+count]-65535/mass)<2,"shortlist mass");
        }
    }
    df::Policy policy{};
    policy.active=true;
    policy.bands[0]={1,1,2,0,-0.5f,2};
    policy.bands[1]={1,0,0,0,0,1};
    policy.bands[2]={1,1,0,0,0,1};
    auto labels=space.take<df::Example>(112);
    df::walk<<<1,512>>>(token,candidates,weights,before,after,drafts,7,true,nullptr,policy,labels);
    check(hipGetLastError());
    auto calibrated=host(drafts,14);
    auto trace=host(labels,112);
    require(std::equal(calibrated.begin(),calibrated.begin()+7,std::vector<int>{0,0,0,1,0,1,0}.begin()),
            "policy band or predecessor drift");
    require(trace[1].id==1 && trace[1].bias==2 && trace[1].lm==-1 && trace[4*16+1].bias==-2,
            "teacher logits or predecessor drift");
    double tail=std::exp(-1.);
    for(int i=2;i<16;i++) tail+=std::exp(-i-2.);
    require(std::abs(calibrated[7]-65535/(1+std::exp(0.5)*tail*tail))<2,"calibrated log odds");

}
void check_rerank() {
    Arena space(2<<20);
    std::vector<B> rows(7*2048),weights(32*2048);
    std::mt19937 rng(187);
    for(auto& b:rows) b=pack_bf((int(rng()%193)-96)*0.012f);
    for(auto& b:weights) b=pack_bf((int(rng()%211)-105)*0.009f);
    auto input=space.upload<B>(rows.data(),rows.size());
    auto bank=space.upload<B>(weights.data(),weights.size());
    auto full=space.take<B>(7*32);
    Matrix lm{bank,32,2048};
    for(int r=0;r<7;r++) gemv<<<4,256>>>(input+r*2048,lm,full+r*32);
    auto gold=host(full,7*32);
    std::vector<Candidate> choices(7*16);
    for(int i=0;i<112;i++) choices[i]={-1000.f,(31-i%32)};
    for(int n:{16,32}) {
        auto ptr=space.upload<Candidate>(choices.data(),choices.size());
        df::rescore<<<dim3(2,7),256>>>(input,Matrix{bank,n,2048},n==16?bank+16*2048:nullptr,ptr);
        check(hipGetLastError());
        auto got=host(ptr,112);
        for(int i=0;i<112;i++) require(got[i].id==choices[i].id &&
            got[i].value==unpack(gold[i/16*32+got[i].id]),"draft shortlist BF16 rescore");
    }
}
void check_long_tail() {
    Arena space(1<<20);
    std::vector<B> keys(8*640);
    Step cursor{0,5};
    auto step=space.upload<Step>(&cursor,1);
    KV view{nullptr,nullptr,step,space.take<B>(16*128),1,0,16};
    for(int pass=0;pass<2;pass++) {
        for(int i=0;i<8;i++) for(int j=0;j<128;j++) keys[i*640+512+j]=pass*8+i+1;
        auto src=space.upload<B>(keys.data(),keys.size());
        preserve_tail<<<16,128>>>(view,src,8);
        cursor.pos+=8;
        check(hipMemcpy(step,&cursor,sizeof(cursor),hipMemcpyHostToDevice));
    }
    auto kept=host(view.tail,16*128);
    for(int i=0;i<16;i++) require(kept[((5+i)%16)*128]==i+1,"DFlash2 tail overwritten");
}

void check_draft_mask() {
    Arena memory(4<<20);
    for(int pos:{0,2046,2048,2057,1048568}) {
        Mark reset(memory);
        Step step{0,pos};
        auto cursor=memory.upload<Step>(&step,1);
        std::vector<B> data(df::pitch*512);
        // Only private mask positions have non-zero values. All keys and
        // queries are zero, so the valid interval gets uniform probability.
        for(int r=0;r<8;r++)
            std::fill_n(data.begin()+(df::ring+r)*512+256,256,pack_bf(float(r+1)));
        auto cache=memory.upload<B>(data.data(),data.size());
        auto q=memory.take<B>(8*2048);
        check(hipMemset(q,0,8*2048*sizeof(B)));
        auto w=memory.take<float>(128*df::pitch);
        auto y=memory.take<B>(8*2048);
        for(bool causal:{false,true}) {
            check(hipMemset(w,0xff,128*df::pitch*sizeof(float)));
            df::score<<<dim3(df::pitch/8,16,8),256>>>(cursor,cache,q,w,causal);
            df::normalize<<<128,256>>>(cursor,w,causal);
            df::values<<<128,1024>>>(cursor,cache,w,y,causal);
            check(hipGetLastError());
            auto output=host(y,8*2048);
            for(int r=0;r<8;r++) {
                int live=causal?r+1:8;
                float expected=float(live*(live+1)/2)/(std::min(pos,2047-r)+live);
                for(int j=0;j<2048;j++)
                    require(std::abs(int(output[r*2048+j])-int(pack_bf(expected)))<=1,"draft attention mask");
            }
        }
    }
}

void check_selection() {
    Arena space(2<<20);
    for(int visible:{1,2048,2051,2052,2055,131071,262144,262148,1048448,1048575,1048576}) {
        for(int tied:{0,1,2}) {
            Mark reset(space);
            int n=visible/4;
            std::vector<float> data(n+1);
            for(int i=0;i<n;i++) data[i]=tied==2?float(i>=n-123):tied?0.f:float((i*1103)%799)/17.f;
            std::vector<int> expected;
            if(n>512) {
                std::vector<int> order(n);
                std::iota(order.begin(),order.end(),0);
                std::stable_sort(order.begin(),order.end(),[&](int a,int b){return data[a]>data[b];});
                for(int j=0;j<2048;j++) expected.push_back(order[j/4]*4+j%4);
            }
            for(int j=n>512?n*4:0;j<visible;j++) expected.push_back(j);
            KV cache{};
            Step step{0,visible-1};
            cache.step=space.upload<Step>(&step,1);
            auto ids=space.take<int>(window);
            auto scores=space.upload<float>(data.data(),data.size());
            select_blocks<<<1,256>>>(cache,scores,n,ids);
            check(hipGetLastError());
            require(host(ids,expected.size())==expected,"causal top-512 or tail mismatch");
            check(hipMemset(ids,0xff,window*sizeof(int)));
            select_waves<<<1,1024>>>(cache,scores,n,ids);
            check(hipGetLastError());
            require(host(ids,expected.size())==expected,"striped top-512 or tail mismatch");
        }
    }
}
}
int main() try {
    check_graph_sequence();
    check_window_tiles();
    check_i8();
    check_gdn_projection<1>();check_gdn_projection<2>();
    check_gdn_projection<3>();check_gdn_projection<4>();check_gdn_projection<6>();check_gdn_projection<8>();
    check_mv<1024,2048>();
    check_mv<2048,512>();
    check_selection();
    check_draft_mask();
    for(int m:{1,2,3,4,5,17,128}) {
        check_gdn_inputs(m,false);
        if(m>1 && m<=4) check_gdn_inputs(m,true);
    }
    check_trials();
    check_commit<16>();check_commit<32>();
    check_shared_branch<1>();check_shared_branch<2>();check_shared_branch<3>();
    check_shared_branch<4>();check_shared_branch<6>();check_shared_branch<8>();
    check_ownership();
    check_publication();
    check_published_graph();
    check_replies();
    check_join();
    check_heads();
    check_selector();
    check_path();
    check_rerank();
    check_long_tail();
    check_hc<6>();check_hc<8>();
    check_vocabulary();
    check_hc<1>();check_hc<2>();check_hc<3>();check_hc<4>();
    check_shared_keys();
    check_index_scores();
    if(direct::enabled("RCPTC_BENCH_VERIFY8")) direct::bench::verify8();
    if(direct::enabled("RCPTC_BENCH_SPARSE")) direct::bench::sparse();
    if(direct::enabled("RCPTC_BENCH_PANELS")) direct::bench::panels();
    return 0;
} catch(const std::exception& ex) {
    std::cerr<<ex.what()<<'\n';
    return 1;
}
