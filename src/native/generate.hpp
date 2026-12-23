// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <ATen/ATen.h>
#include <ATen/core/ivalue.h>

namespace rcptc_native {
using Bank = c10::Dict<std::string,at::Tensor>;
class Runner : public torch::CustomClassHolder {
    struct Impl;
    std::unique_ptr<Impl> impl;
public:
    Runner(Bank weights, bool ordered, bool fused, bool graphs);
    ~Runner();
    void enable_bf16_index();
    void configure(bool attention_graphs, bool coalesce);
    std::tuple<at::Tensor,at::Tensor> run(at::Tensor prompt, int64_t limit, int64_t chunk, bool trace);
    std::vector<Bank> batch(std::vector<at::Tensor>,std::vector<Bank>,
                            std::vector<int64_t>,std::vector<int64_t>);
    std::vector<int64_t> stats();
};
std::tuple<at::Tensor,at::Tensor> generate(Bank,at::Tensor,int64_t limit,int64_t chunk);
}
