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
    template<class Transport> void replay(hipStream_t s,Transport* peer) const {
        for(const auto& step:steps) {
            step->before.launch(s);
            peer->issue(s,step->packet,[&](hipStream_t remote){step->remote.launch(remote);});
            step->local.launch(s);
            peer->join(s);
        }
        tail.launch(s);
    }
};
}
