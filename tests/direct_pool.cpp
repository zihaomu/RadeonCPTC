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
    return 0;
} catch(const std::exception& ex) {
    std::cerr<<ex.what()<<'\n';
    return 1;
}
