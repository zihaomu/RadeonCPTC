// SPDX-License-Identifier: Apache-2.0
#include "../src/direct/pool.hpp"
#include <iostream>

namespace {
template<class F> void rejects(F fn) {
    try { fn(); } catch (const std::runtime_error&) { return; }
    throw std::runtime_error("accepted invalid operation");
}
}
int main() try {
    using direct::require;
    direct::Pool p(2,513);
    int a=p.acquire(), b=p.acquire();
    require(a!=b,"slot alias");
    rejects([&]{p.acquire();});
    require(p.extend(a,256).size()==1,"boundary");
    int id=p.extend(a,1)[0];
    require(p.extend(b,1)[0]!=id,"page alias");
    require(!p.has_space(257) && p.has_space(256),"admission");
    rejects([&]{p.extend(b,513);});
    require(p.extend(a,257).size()==2 && !p.has_space(1),"allocation rollback");
    p.release(a);
    rejects([&]{p.release(a);});
    rejects([&]{p.extend(a,1);});
    require(p.has_space(512) && !p.has_space(513),"free count");
    require(p.acquire()==a && p.extend(a,1)[0]==id,"reuse");
    p.release(a);
    p.release(b);
    rejects([&]{p.has_space(0);});
    rejects([&]{p.has_space(514);});
    require(p.has_space(513),"reclaim");
    direct::Pool shared(3,4*256);
    int parent=shared.acquire(),left=shared.acquire(),right=shared.acquire();
    auto page=shared.extend(parent,257)[0];
    shared.share(left,parent,1);
    shared.share(right,parent,1);
    shared.extend(left,257);
    shared.extend(right,257);
    require(shared.available()==0 && shared.pages(left)[0]==page,"sharing");
    require(shared.pages(left)[1]!=shared.pages(right)[1],"private tail");
    shared.release(parent);
    shared.release(left);
    require(shared.available()==2 && shared.pages(right)[0]==page,"live child");
    shared.release(right);
    require(shared.available()==4,"last reference");
    direct::Pool million(1,1048576);
    int slot=million.acquire();
    require(million.extend(slot,1048576).size()==4096 && !million.has_space(1),"last KV page");
    rejects([&]{million.extend(slot,1048577);});
    million.release(slot);
    require(million.available()==4096,"reclaim full context");
    return 0;
} catch(const std::exception& ex) {
    std::cerr<<ex.what()<<'\n';
    return 1;
}
