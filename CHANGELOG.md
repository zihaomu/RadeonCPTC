# Milestones

## GDN fusion, compact routing and segmented TP2 graphs · 2026-12-24

Direct fuses GDN input preparation and gate projections, sends one Gate/Up input per token and schedules shared expert work before waiting for the second rank. Single-slot TP2 decode and MTP can opt into rank-local HIP graphs with explicit peer transfers. [TP1 measurements and validation](benchmarks/results/20261224-gdn/README.md) show a median paired greedy decode gain of 3.0% on one R9700. The new TP2 path still needs a physical two-card comparison. The default TP2 schedule uses explicit streams.

## Direct HC, QSA and TP2 vocabulary kernels · 2026-12-24

Direct fuses HC projections for decode and verification, shares i4r dequantization across heads and reuses paged index keys across adjacent queries. The second rank returns one eight-byte vocabulary candidate per position. [Paired tests and streaming checks](benchmarks/results/20261224-decode/README.md) cover TP1 Graph, TP2, greedy output, MTP, HTTP and state recovery. Across 28 paired TP2 greedy requests the median decode improvement was 7.3%. The checkpoint, KV layout and default draft depth are unchanged.

## Direct service on Radeon · 2026-12-24

The [independent service](docs/native-engine/service.md) runs the same native executor as the C++ CLI. Rust handles request queues, SSE, session publication and tiered storage. Direct supports independent decode rows, versioned slot handles, shared sealed KV pages and explicit drain. The [qualification report](benchmarks/results/20261224-service/README.md) separates service, CLI and restart measurements. A separate test executable simulates a missing TP2 acknowledgement. The existing integrated package retains its entry points.

## Rust service and Direct execution plan · 2026-12-24

The [mainline plan](docs/native-engine/rust-control-plane.md) assigns request scheduling and tiered session storage to Rust and Tokio. C++ Direct will own device execution and HIP resource lifetimes. The first milestone extracts a shared executor and a batch C ABI for the CLI and Rust driver. This decision changes documentation only. The Rust service and its hardware qualification are pending.

## Native prefill, tensor parallelism and MTP · 2026-12-24

[Direct](docs/native-engine/direct.md) now compacts live expert tiles, shares grouped V decoding and reuses a TP1 prefill workspace. TP2 shards routed expert banks and vocabulary rows. Native MTP verifies up to three drafts and commits only the accepted recurrent state. [Hardware measurements](benchmarks/results/20261224-direct-parallel/README.md) include 8K and 128K prompts, acceptance counts and comparisons with greedy output.

## RadeonCPTC Direct · 2026-12-24

[Direct](docs/native-engine/direct.md) adds a TP1 executor with no dependency on PyTorch, ATen or the integrated runtime. It uses a shared KV page budget, per-slot recurrent state, full-step HIP Graph replay and a single-row expert kernel. [Reproduction and measurements](benchmarks/results/20261224-direct/README.md) cover graph parity, interleaved requests, task checks and differences from the ATen control.

## Configurable QSA lookahead · 2026-12-23

[Experimental controls and 128K results](docs/native-engine/kv-lookahead.md) cover an optional early index callback, interchangeable predictors and bounded host prefetch in the standalone Qwen4 executor. The target layer still selects every group used by attention. The feature is off by default.

## Standalone native engine prototype · 2026-12-23

[Build instructions](docs/native-engine/run.md) and [hardware checks](benchmarks/results/20261223-native-engine/README.md) cover the first implementations of P1 through P8. The eager executor runs 40 Qwen4 layers, batches requests, persists committed cursors, migrates paused sessions and restores shared branches. Tensor parallelism currently covers routed experts. KV selection and MTP remain experimental. The integrated package, default decode policy and model format are unchanged.

## Native engine implementation plans · 2026-12-23

The [eight implementation plans](docs/native-engine/README.md) define 32 tasks and their acceptance tests. The first end-to-end demonstration will restore a 128K session after process exit on one R9700, then fork three agents from the same prefix. This documentation update leaves runtime behavior and experimental weights unchanged.

## Independent runtime proposal · 2026-12-23

The [design](docs/native-runtime.md) and [roadmap](ROADMAP.md#独立引擎实施顺序) describe a standalone HIP kernel library, a C++ model runner, FreeToken-style scheduling and session recovery across VRAM, host memory and NVMe. Checkpoints and quantization recipes remain experimental. This milestone covers documentation only. Published timings still describe the integrated development build.

## Fresh BF16 conversion and recovery · 1.0.0-dev

The [new checkpoint report](benchmarks/results/20261222-full/README.md) covers a complete 39.19 GiB encode and identical single-card recovery of 600 missing tensors, 2,880 scheduled requests, four paired near-1M prompts, and separate probability probes at two MTP depths. All nine median ratios reach parity. A separate Top-1 check on 32,768 new positions passed after the first inconclusive interval. Decode uncertainty and cross-depth behavior keep the release open.

## Installed runtime validation · 1.0.0-dev

The [packaged evaluation](benchmarks/results/20261222-runtime/installed.md) covers single and dual GPU execution, Docker isolation, mixed requests, crash recovery and three prompt lengths. The [quantizer fix](https://github.com/zihaomu/RadeonCPTC/commit/fcaacba) lowers the threshold for tracking finished experts during conversion. Retain the original program to resume an older conversion. The native inference engine remains byte-identical. The numerical acceptance check reports uncertainty and unmet quality budgets. The project remains in development.

## Installation · 1.0.0-dev

Added a relocatable Linux package, a container recipe, calibrated rank reconstruction, CLI examples and the [first built-in runtime evaluation](benchmarks/results/20261222-runtime/README.md). The same-weight model replay matches the host. Cross-depth generation, confidence bounds on quality and the strict speed target remain open. No stable tag.

## KV and continuous batching · v0.7–v0.8 development

Added an offline CPTC attention diagnostic, online cache screening, depth replay and an HTTP contract test. i4r remains the default. The alternate HIP caches use scalar quantization. TP2 MTP0–3 pass individual replays but differ across depths, including on the original host.

## Built-in engine · v0.4–v0.6 development

Linked Qwen4, the conversion pipeline and gfx1201 kernels into a self-contained runtime derived from the pinned Apache-2.0 core. Added TP1, TP2, MTP configuration and resource checks. No external plugin directory is required.

## Checkpoint · v0.3 development

Added a [RAD v2 reader and cache importer](docs/checkpoint.md), Safetensors inventory and RADGRAM2 shape checks. Kept the original single-matrix format.

## Routed MoE · v0.2 development

Added TP1 and TP2 projection shapes, HIP activation, FWHT128, A8 quantization, weighted combine and a [no-checkpoint test](docs/torch.md#complete-routed-branch). Retained the tuned two-group kernel for TP2.

## 2026-12-22 · Development roadmap

Added the [six-stage roadmap](ROADMAP.md) and eight implementation plans covering v0.2 through v1.0. Each plan identifies dependencies, experiments, acceptance criteria, fallback options and a place to record implementation commits. The [native MoE study](docs/plans/v0.2-native-moe.md) is the next proposed milestone. This documentation update makes no runtime changes.

## 2026-12-22 · Project setup

Defined the independent codec and HIP library boundary, the optional Radiance adapter and the parity criteria. No timing claims at this milestone.

## 2026-12-22 · Portable codec

Added a 2/3/4-bit circular encoder, decoder, device layout conversion and file CLI. CPU tests exercise every decoder state, non-byte-aligned packing, circular seams, numerical error and damaged files. The standalone file is one tensor, separate from the calibrated Qwen4 model.

## 2026-12-22 · RDNA4 native library

Added a gfx1201 HIP C ABI with reusable routing plans, fused CPTC4 decode, dot4 and WMMA. Verified HIP graph capture and replay on Radeon AI PRO R9700. All 8,982,528 BF16 outputs matched the exact-scale scalar fixtures across 22 batch lengths from 1 to 2048.

## 2026-12-22 · Standalone inference CLI

Extracted both TP2 shards of Qwen4 block 0 expert 0 from the calibrated CPTC model. With synthetic activations at M=1,2,17,33,257 the native BF16 output had 0.165–0.228% relative L2 error against FP64 multiplication of the same quantized operands. This measures kernel arithmetic and output rounding only. It does not measure model quality against BF16 weights.

## 2026-12-22 · Pinned Qwen4 adapter

Added isolated stock/native builds, compact encoding validation, layout conversion, shared kernel dispatch and TP2 serving configuration. The calibrated recipe passed the 22,149-weight plan. Three actual BF16 expert re-encodes matched the archived candidate's code and scale bytes. The full evaluation uses that existing checkpoint.

## 2026-12-22 · Device-side routing

Added a device prefix sum API for changing MoE assignments during HIP graph replay. Static and dynamic launches agreed on all fixtures. Replaying after moving all rows to expert zero also passed, with 17,965,056 BF16 values checked against the CPU oracle in total. Installation and relative library loading passed in a clean prefix.

## 2026-12-22 · Matched operator and service benchmarks

Added a real plugin versus independent HIP comparison, plus a paired 8K, 128K and near-1M server harness. A 256-expert run exposed differences in rounding for sparse intermediate batches. Aligned dot4 and WMMA dispatch with the Qwen4 host for those shapes. A rerun on the initial synthetic fixture matched every BF16 value at ten token lengths.

## 2026-12-22 · ROCm PyTorch and padded banks

Added a native host file loader, PyTorch stream and graph binding, and an explicit API for padded expert strides. The graph test passed six splits across 8 and 257 rows on two real expert shards. The highest relative L2 error against FP64 multiplication of the same quantized operands was 0.166%. The compact and padded variants passed all 10 plugin comparisons. Padding alone did not close the four-token gap.

## 2026-12-22 · Indexed weight banks and measurement correction

Added a plan constructor for non-contiguous expert allocations. The microbenchmark now rotates pointers within one physical bank for each arm. The previous library fixture duplicated storage and changed cache reuse. On the first retest card the compact four-token result changed from 0.95–0.97× to 1.017–1.024× of W4NL. This is a comparison correction. The kernel and the hosted benchmark are unchanged.

## 2026-12-22 · First paired service report

Published [operator and service results](benchmarks/results/20261222/README.md), Chinese quick start and CI checks that recompute the paired report. All 36 baseline and 36 candidate generations matched their respective earlier references. At 128K the candidate reached 101.31% prefill, 100.34% decode and 101.47% inverse E2E. The strict across-context target remains open. The hosted service still depends on Radiance.
