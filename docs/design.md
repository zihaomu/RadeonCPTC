# Design and performance contract

[Independent runtime design (中文)](native-runtime.md) · [Implementation order](../ROADMAP.md#独立引擎实施顺序) · [Current package](runtime.md)

## Boundaries

1. The portable codec defines column-wise circular bitstreams, a versioned tensor container and a deterministic reference. The decoder is the oracle for device tests.
2. The HIP library takes packed weights, sorted activations and expert offsets. It owns no process-global stream. A dense layer is the one-expert case. The initial optimized geometry is N=2048, K=256 per TP2 rank. Shape checks must reject unsupported calls.
3. The 1.0.0-dev package links a pinned Radiance core at build time. Keep that build as a reference during migration. Extract only kernels that pass standalone tests and preserve their provenance and license notices.
4. The proposed C++ runtime owns the model runner, FreeToken-style request scheduling, sampling, TP and MTP. Start with TP1 on gfx1201 and verify layer outputs before enabling concurrency. Qualify gfx1200 and gfx11 separately.
5. Keep active KV in VRAM when it fits. Add bounded host memory and NVMe session recovery before testing on-demand QSA reads. Use i4r to isolate placement costs from [KV quantization](plans/v0.7-cptc-kv-cache.md).
6. Checkpoints, calibration recipes, codebooks and model containers remain experimental. Record digests per experiment. Hold weights constant when comparing engines and start a new comparison when the weights change.

## Release gates

- Verify every 16-bit decoder state, circular boundaries, random non-symmetric products, invalid inputs, empty experts, and lengths around tile boundaries. Compare against the reference before accepting timings.
- Compare kernels on identical routes, data shapes and devices. Record warmups, distribution and clock domain. Keep instrumented runs separate from request timing.
- Compare official Qwen4-35B-A3B IQR-V4 to an otherwise matched CPTC Down model. Run independent starts in ABBA order on the same R9700 pair. Hold TP2, batch 1, MTP3, WHT6, i4r KV, prefix cache off, chunk 2048 and natural EOS fixed. Log generated length, step counts and prompt pairs. Check correctness separately against the previous CPTC implementation.
- Compare paired median prefill throughput, decode throughput and inverse wall time at 8K, 128K and near 1M. Target 1.00x for all three. Report uncertainty and sample count. A median near one is not a guarantee. No cross-device pooling or substitution of outliers.
- A hosted run validates the integration only. End-to-end parity of a future independent runtime requires its own numbers.
- Build the runtime and converter from this repository with documented toolchains and libraries. Verify that no upstream checkout, core, private ABI or plugin is required. Compare resumed sessions against uninterrupted runs, including cancellation and incomplete writes.

## Development

Use GitHub as the source of record. Every milestone commit describes the change, validation and limits. Keep raw weights, user prompts, tokens, credentials, generated libraries and host paths out of git. Publish small reproducible fixtures, benchmark commands and machine-readable summaries instead.
