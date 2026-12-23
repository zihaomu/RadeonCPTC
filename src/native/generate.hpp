// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <ATen/ATen.h>

namespace rcptc_native {
using Bank = c10::Dict<std::string,at::Tensor>;
std::tuple<at::Tensor,at::Tensor> generate(Bank,at::Tensor,int64_t limit,int64_t chunk);
}
