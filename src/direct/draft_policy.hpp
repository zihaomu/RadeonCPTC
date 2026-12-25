// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <cmath>
#include <fstream>
#include <stdexcept>
#include <string>

namespace direct::df {
// Each position bucket has four ranking coefficients and two log-odds
// calibration coefficients. This POD is copied into the captured launch.
struct Policy {
    struct Band { float lm,transition,first,second,offset,slope; };
    Band bands[3]{};
    bool active=false;
    static Policy load(const std::string& file) {
        Policy p;
        if(file.empty()) return p;
        std::ifstream input(file);
        std::string version,extra;
        if(!(input>>version) || version!="RCDFPOL1") throw std::runtime_error("invalid DFlash policy version");
        for(auto& v:p.bands) {
            if(!(input>>v.lm>>v.transition>>v.first>>v.second>>v.offset>>v.slope))
                throw std::runtime_error("incomplete DFlash policy");
            for(float x:{v.lm,v.transition,v.first,v.second,v.offset,v.slope})
                if(!std::isfinite(x) || std::abs(x)>16) throw std::runtime_error("invalid DFlash coefficient");
            if(v.lm<=0 || v.slope<=0) throw std::runtime_error("invalid DFlash scale");
        }
        if(input>>extra) throw std::runtime_error("trailing DFlash coefficients");
        p.active=true;
        return p;
    }
};
struct Example { int id; float lm,bias; };
}
