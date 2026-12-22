// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct rcptc_plan rcptc_plan;

// Return hipError_t as int. Currently N=2048, K=256 and 1..256 experts.
// offsets is a host prefix sum with experts+1 elements starting at 0.
// Device weights and scales are contiguous [experts, N*K/8] and
// [experts, N+K/128]. They must outlive all launches. Plans bind the current
// device and hold immutable metadata for a fixed expert routing histogram.
int rcptc_create(rcptc_plan** out, uint32_t n, uint32_t k, uint32_t experts,
                 const int32_t* offsets, const uint32_t* weights, const float* scales);
// Enqueue with no allocation or synchronization. X is int8 [rows, K] in
// expert order. XS is f32 [rows, K/128]. Y is BF16 [rows, N] in the same
// order. Use distinct device buffers. stream is a hipStream_t or NULL.
int rcptc_run(const rcptc_plan* plan, const int8_t* x, const float* xs,
              uint16_t* y, void* stream);
// Caller synchronizes all uses before destruction on the original device.
int rcptc_destroy(rcptc_plan* plan);
const char* rcptc_error(int status);

#ifdef __cplusplus
}
#endif
