// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "runtime.hpp"

namespace direct {
// Captures never cross a device boundary. A TP2 step is a sequence of
// rank-local graphs separated by explicit P2P transfers and event edges.
// Only stable arena addresses are retained. Token IDs, routing and positions
// are read from device memory on every launch.
struct Dispatch {
    const void *request,*reply;
    void* destination;
    size_t send_bytes,receive_bytes;
    bool captured=false;
    bool published=false;
};

class DeviceGraph {
    hipGraphExec_t exec=nullptr;
    int device=0;
public:
    DeviceGraph()=default;
    DeviceGraph(const DeviceGraph&)=delete;
    ~DeviceGraph() {
        if(!exec) return;
        if(device) (void)hipSetDevice(device);
        (void)hipGraphExecDestroy(exec);
        if(device) (void)hipSetDevice(0);
    }
    void instantiate(hipGraph_t graph) {
        check(hipGetDevice(&device));
        check(hipGraphInstantiate(&exec,graph,nullptr,nullptr,0));
    }
    bool ready() const {return exec!=nullptr;}
    void launch(hipStream_t stream) const {check(hipGraphLaunch(exec,stream));}
};

// Ensure an exception cannot leave a stream in capture mode.
class Capture {
    hipStream_t stream=nullptr;
public:
    Capture()=default;
    Capture(const Capture&)=delete;
    ~Capture() {
        if(!stream) return;
        hipGraph_t graph=nullptr;
        (void)hipStreamEndCapture(stream,&graph);
        if(graph) (void)hipGraphDestroy(graph);
    }
    void begin(hipStream_t s) {
        check(hipStreamBeginCapture(s,hipStreamCaptureModeThreadLocal));
        stream=s;
    }
    void finish(DeviceGraph& target) {
        hipGraph_t graph=nullptr;
        auto status=hipStreamEndCapture(stream,&graph);
        stream=nullptr;
        try {
            check(status);
            target.instantiate(graph);
        } catch(...) {
            if(graph) (void)hipGraphDestroy(graph);
            throw;
        }
        (void)hipGraphDestroy(graph);
    }
};

// Diagnostic only. All markers use the same primary stream and clock.
// Measure the interval around the dependency and an adjacent empty pair.
// Query after the existing D2H completion, never synchronize a layer.
struct JoinTrace {
    struct Stamp {
        hipEvent_t e{};
        Stamp() { check(hipEventCreate(&e)); }
        Stamp(const Stamp&)=delete;
        ~Stamp() { (void)hipEventDestroy(e); }
        void record(hipStream_t s) { check(hipEventRecord(e,s)); }
        float since(const Stamp& other) const {
            float ms=0;
            check(hipEventElapsedTime(&ms,other.e,e));
            return ms*1000.f;
        }
    };
    struct Span { Stamp begin,end,control; };
    std::unique_ptr<Span[]> markers;
    size_t capacity=0,active=0;
    unsigned calls=0;
    Span* sample(size_t n) {
        if(!n || (++calls%8)) return nullptr;
        if(n>capacity) {
            markers=std::make_unique<Span[]>(n);
            capacity=n;
        }
        active=n;
        return markers.get();
    }
    void report(int width) {
        if(!active) return;
        std::cerr<<"join_width="<<width<<" sample="<<calls<<" count="<<active<<" join_us=";
        for(size_t i=0;i<active;i++) {
            auto& m=markers[i];
            std::cerr<<(i?",":"")<<m.end.since(m.begin);
        }
        std::cerr<<" marker_us=";
        for(size_t i=0;i<active;i++) {
            auto& m=markers[i];
            std::cerr<<(i?",":"")<<m.control.since(m.end);
        }
        std::cerr<<'\n';
        active=0;
    }
};

struct Graph {
    struct Exchange {
        Dispatch packet;
        DeviceGraph before,local,remote;
        explicit Exchange(Dispatch p):packet(p) {}
    };
    std::vector<std::unique_ptr<Exchange>> steps;
    DeviceGraph tail;
    Graph()=default;
    Graph(const Graph&)=delete;

    // Construct a fresh plan once. The caller keeps the capture object on
    // the stack so failures unwind before the executor is quarantined.
    struct Builder {
        Graph& plan;
        hipStream_t stream;
        Capture primary;
        bool pending=false;
        Builder(Graph& g,hipStream_t s):plan(g),stream(s) {primary.begin(s);}
        template<class F> void issue(Dispatch packet,F capture_remote) {
            require(!pending,"overlapping TP2 packets");
            plan.steps.push_back(std::make_unique<Exchange>(packet));
            auto& step=*plan.steps.back();
            primary.finish(step.before);
            capture_remote(step.remote);
            primary.begin(stream);
            pending=true;
        }
        void join() {
            require(pending,"unexpected TP2 join");
            primary.finish(plan.steps.back()->local);
            primary.begin(stream);
            pending=false;
        }
        void finish() {
            require(!pending,"unjoined TP2 packet");
            primary.finish(plan.tail);
        }
    };
    template<class Transport> void replay(hipStream_t s,Transport* peer,JoinTrace* trace=nullptr) const {
        auto mark=trace?trace->sample(steps.size()):nullptr;
        for(const auto& step:steps) {
            step->before.launch(s);
            auto local=peer->local_first?&step->local:nullptr;
            peer->issue(s,step->packet,[&](hipStream_t remote){step->remote.launch(remote);},local);
            if(!local) step->local.launch(s);
            if(mark) mark->begin.record(s);
            peer->join(s);
            if(mark) {
                mark->end.record(s);
                mark->control.record(s);
                ++mark;
            }
        }
        tail.launch(s);
    }
};
}
