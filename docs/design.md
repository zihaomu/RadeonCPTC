# Design and performance contract

## Boundaries

1. The portable codec defines column-wise circular bitstreams, a versioned tensor container and a deterministic reference. The decoder is the oracle for device tests.
2. The HIP library takes packed weights, sorted activations and expert offsets. It owns no process-global stream. A dense layer is the one-expert case. The initial optimized geometry is N=2048, K=256 per TP2 rank. Shape checks must reject unsupported calls.
3. An optional adapter connects the same decoder to a pinned Radiance revision. Keep graph scheduling, sampling, attention, KV and TP in the host until independent implementations pass matched tests.
4. The [roadmap](../ROADMAP.md) starts with [Gate/Up and complete MoE execution](plans/v0.2-native-moe.md) and a [calibrated checkpoint pipeline](plans/v0.3-quantizer.md). Independent TP1 and TP2 execution follow. Target gfx1201 first, qualify gfx1200 and gfx11 separately.
5. [Quantized KV](plans/v0.7-cptc-kv-cache.md) requires separate codecs, quality controls and tests. Continuous batching can proceed on i4r while the cache experiment runs.

## Release gates

- Verify every 16-bit decoder state, circular boundaries, random non-symmetric products, invalid inputs, empty experts, and lengths around tile boundaries. Compare against the reference before accepting timings.
- Compare kernels on identical routes, data shapes and devices. Record warmups, distribution and clock domain. Keep instrumented runs separate from request timing.
- Compare official Qwen4-35B-A3B IQR-V4 to an otherwise matched CPTC Down model. Run independent starts in ABBA order on the same R9700 pair. Hold TP2, batch 1, MTP3, WHT6, i4r KV, prefix cache off, chunk 2048 and natural EOS fixed. Log generated length, step counts and prompt pairs. Check correctness separately against the previous CPTC implementation.
- Compare paired median prefill throughput, decode throughput and inverse wall time at 8K, 128K and near 1M. Target 1.00x for all three. Report uncertainty and sample count. A median near one is not a guarantee. No cross-device pooling or substitution of outliers.
- A hosted run validates the integration only. End-to-end parity of a future independent runtime requires its own numbers.

## Development

Use GitHub as the source of record. Every milestone commit describes the change, validation and limits. Keep raw weights, user prompts, tokens, credentials, generated libraries and host paths out of git. Publish small reproducible fixtures, benchmark commands and machine-readable summaries instead.
