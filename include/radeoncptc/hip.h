// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <stdint.h>
#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct rcptc_plan rcptc_plan;

// Rotated i4r [length,2,260] to BF16 [count,2,2,256] in K/V,head order.
// IDs outside [0,length) produce zeroes. No scaling or rotation of queries.
int rcptc_selected_kv(const uint8_t* cache, const int64_t* ids, uint16_t* dst,
                      int length, int count, void* stream);
// FP32 four-tap causal convolution + SiLU and signed FWHT256.
int rcptc_causal4(const float* x, const float* w, float* y, int rows, int stride, void* stream);
int rcptc_rotate256(const float* x, const float* sign, float* y, int groups, int post, void* stream);
// QSA scores for rows <= 64. Q [rows,4,128] FP32, keys [groups,128] BF16,
// scores [rows,groups] FP32, with incomplete and future groups masked.
int rcptc_qsa_scores(const float* q, const uint16_t* keys, float* scores,
                    int rows, int groups, int pos, void* stream);
// Qwen4 scan. QK and V are [steps,4096], decay and beta [steps,32].
// The caller owns the mutable FP32 state [32,128,128] and output [steps,4096].
int rcptc_gdn(const float* qk, const float* v, const float* decay, const float* beta,
              float* state, float* out, int steps, void* stream);

// TP2 rank-local KV [length,1,260], output [count,2,1,256].
// TP2 GDN uses 16 value heads, 8 Q/K heads, half the full scan widths.
int rcptc_selected_head(const uint8_t* cache, const int64_t* ids, uint16_t* dst,
                        int length, int count, void* stream);
int rcptc_gdn_half(const float* qk, const float* v, const float* decay, const float* beta,
                   float* state, float* out, int steps, void* stream);

// Device buffers on the caller's stream. Source BF16 [rows,k] or, with
// gated=1, [rows,2*k]. Output A8 [rows,k] and FP32 [rows,k/128].
int rcptc_transform(const uint16_t* src, int8_t* x, float* scales, uint32_t rows,
                    uint32_t k, int gated, void* stream);
// BF16 [tokens*8,2048] in sorted order, inverse permutation and FP32 weights
// [tokens,8] in routing order. Output FP32 [tokens,2048].
int rcptc_combine(const uint16_t* down, const int32_t* inverse, const float* weights,
                  float* out, uint32_t tokens, void* stream);
// Load a specific projection shape. Capacities are element counts.
int rcptc_load_matrix(const char* path, uint32_t n, uint32_t k, uint32_t* words,
                      size_t nw, float* scales, size_t ns);

// Load a validated [2048,256] CPTC4 file into host arrays. Capacities are
// element counts, with 65536 uint32 words and 2050 float scales required.
int rcptc_load_host(const char* path, uint32_t* words, size_t nw, float* scales, size_t ns);

// Return hipError_t as int. Qwen4 Down [2048,256/512] or Gate+Up [512/1024,2048],
// 1..256 experts. For Gate+Up, store all Gate rows then all Up rows.
// offsets is a host prefix sum with experts+1 elements starting at 0.
// Pass NULL for a weights-only plan used exclusively by rcptc_run_routed.
// Device weights and scales are contiguous [experts, N*K/8] and
// [experts, N+K/128]. They must outlive all launches. Plans bind the current
// device and hold immutable metadata for a fixed expert routing histogram.
int rcptc_create(rcptc_plan** out, uint32_t n, uint32_t k, uint32_t experts,
                 const int32_t* offsets, const uint32_t* weights, const float* scales);
// For existing padded weight banks. Both strides count 32-bit elements
// between experts. The word stride must be divisible by four.
int rcptc_create_strided(rcptc_plan** out, uint32_t n, uint32_t k, uint32_t experts,
                         const int32_t* offsets, const uint32_t* weights, uint32_t word_stride,
                         const float* scales, uint32_t scale_stride);
// One host list of aligned device addresses per plane. The host arrays are
// copied during setup. The referenced allocations must outlive the launches.
int rcptc_create_indexed(rcptc_plan** out, uint32_t n, uint32_t k, uint32_t experts,
                         const int32_t* offsets, const uint32_t* const* weights,
                         const float* const* scales);
// Enqueue with no allocation or synchronization. X is int8 [rows, K] in
// expert order. XS is f32 [rows, K/128]. Y is BF16 [rows, N] in the same
// order. Use distinct device buffers. stream is a hipStream_t or NULL.
int rcptc_run(const rcptc_plan* plan, const int8_t* x, const float* xs,
              uint16_t* y, void* stream);
// Dynamic routing uses a trusted device prefix sum [experts+1] with
// offsets[0]=0, offsets[experts]=rows, sorted in nondecreasing order.
// rows must be 1..1048576. The size query returns SIZE_MAX for invalid
// dimensions. Scratch is 4-byte aligned device memory, distinct for each
// concurrent invocation. No scratch is needed for rows <= 32.
// Both calls below also accept a plan created with a host prefix sum.
size_t rcptc_workspace_size(const rcptc_plan* plan, uint32_t rows);
int rcptc_run_routed(const rcptc_plan* plan, uint32_t rows, const int32_t* offsets,
                     const int8_t* x, const float* xs, uint16_t* y,
                     void* scratch, size_t bytes, void* stream);
// Deterministic reference dispatch. Use one unbiased integer accumulation per
// 128-column group, including singleton experts and K=256. No scratch needed.
// Same dynamic device prefix and input contracts as rcptc_run_routed.
int rcptc_run_uniform(const rcptc_plan* plan, uint32_t rows, const int32_t* offsets,
                      const int8_t* x, const float* xs, uint16_t* y, void* stream);
// Caller synchronizes all uses before destruction on the original device.
int rcptc_destroy(rcptc_plan* plan);
const char* rcptc_error(int status);

#ifdef __cplusplus
}
#endif
