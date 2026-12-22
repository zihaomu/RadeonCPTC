# Qwen4-35B-A3B · built-in engine on R9700

Test date 2026-12-22. These are development measurements. The runtime statically links a derivative of the pinned Apache-2.0 Radiance core with the Qwen4 architecture and RadeonCPTC's projection kernels. No upstream executable or loadable engine modules are needed at inference time. [Build and run](../../../docs/runtime.md) · [Source attribution](../../../THIRD_PARTY.md) · [Artifact identifiers](artifacts.json).

[Packaged engine results, startup, memory and recovery tests](installed.md) cover the installation artifact separately. No prompts from different builds are pooled.

## Product comparison

A is unmodified Radiance at `5a82446fe12c2f2e0b0cd4c9d87d6bc9dbd713c9` with the official IQR-V4 model. N is the first built-in executable with the pre-existing calibrated CPTC Down model. This measures a combined weight and engine change. Later builds also include the TP1 projection kernel, stricter token-limit checks and experimental cache support. The executable hashes in the artifact record distinguish the builds.

Both arms used TP2, batch 1, WHT6, i4r, expert tiering, the n-gram table in host RAM, fixed MTP3, no prefix reuse, 2K chunks, a 1M window and greedy natural EOS capped at 256 generated tokens. The short suite used physical cards 0 and 1, the long suite used 5 and 6. Each suite restarted the server in A–N–N–A order. The two suites and other development work shared the host. Compilation, model assembly and memory traffic could affect individual measurements. The slowest 128K baseline request was retained. There was no isolated repeatability study for this build.

| Actual input | Pairs | A prefill | N prefill | A decode | N decode | N TTFT | N wall |
|---|---:|---:|---:|---:|---:|---:|---:|
| 8K | 16 | 16.74K | 16.89K | 276.87 | 281.22 | 0.49 s | 1.03 s |
| 128K | 16 | 15.13K | 15.30K | 265.00 | 267.35 | 8.61 s | 9.25 s |
| Near 1M | 2 | 10.04K | 9.77K | 90.73 | 93.44 | 107.53 s | 109.94 s |

Speeds are tokens/s. The table above gives arm medians. Below, the statistic is the median of per-prompt ratios, using inverse wall time for end to end. This pairing can change the direction relative to dividing the two arm medians. The 95% bootstrap intervals resample prompts. Startup-level variation remains visible in [per-start results](service.json).

| Input | Prefill | Decode | End to end |
|---|---:|---:|---:|
| 8K | 99.38% [99.23, 101.67] | 100.55% [96.77, 102.68] | 103.28% [96.63, 105.61] |
| 128K | 100.94% [99.94, 101.24] | 100.14% [96.48, 104.30] | 101.45% [100.09, 102.47] |
| Near 1M | 97.28% | 102.75% | 97.11% |

The long prompts contain 1,048,256 tokens. The two paired requests used Chinese and code prompts. The separate 8K controls on the long pair are excluded from the short-suite medians. At near 1M, N generated 443 tokens and A generated 389 in total. The speed target requires every cell to reach 100%. The sample is too small to establish stable long-window performance. All 36 N samples, including controls, reproduce the hosted candidate's prompt and output digests, lengths and MTP counters. The 36 A samples also match their prior runs.

## Quantization and model fidelity

The [checkpoint importer](../../../docs/checkpoint.md) reassembled all 10,230 calibrated Down tensors, left ten protected experts and the draft layer intact, and matched the known 39.19 GiB checkpoint byte for byte. The BF16 conversion plan found 1,466 source tensors in 33 shards and 22,149 logical weights. The plan estimated 39.10 GiB. Reassembly and a full fresh GPTQ encode are distinct paths.

For the rebuilt checkpoint, TP2 WHT6 with BF16 KV and MTP disabled reproduced four reference files exactly on 32 held-out documents and 8,192 prediction positions. The comparison covers token IDs, per-position scores, the top 16 values and the stored FP16 log-probability tail. The [paired quality data](quality.json) derive from the earlier same-weight BF16 study RAD-BENCH013. GSM8K was not rerun with this binary.

| Metric | IQR-V4 | CPTC Down | Decision |
|---|---:|---:|---|
| Perplexity | 5.0785 | 5.0918 | Slight increase |
| Mean KL to BF16 | 0.044523 | 0.040518 | Ratio 0.9101, 95% CI [0.8514, 0.9681] |
| BF16 top-1 agreement | 92.49% | 92.26% | Difference −0.23 pp, CI [−0.88, +0.42] |
| GSM8K | 1270/1319 | 1264/1319 | Difference −0.45 pp, CI [−1.29, +0.38] |

The top-1 and GSM8K lower confidence limits cross the respective −0.5 and −1 pp budgets. This leaves non-inferiority unproven. A lower average KL cannot by itself justify a general accuracy claim.

## Execution and replay

* The independent HIP Down test matched 17,965,056 BF16 scalar outputs and passed graph replay. Synthetic full routed MoE tests covered TP1 and TP2 layouts and 1, 2, 17 and 129 input tokens. The largest relative L2 of the combined output versus dense reconstruction with the same A8 input was 0.001867.
* TP1 generated Chinese and English text with expert offload. The [service contract test](../../../tests/service.py) exercised text, chat, usage, SSE, disconnect recovery and four concurrent sequences at 8K. Unknown models returned 404. Zero, invalid negative and overflowing limits and oversized inputs returned 400. The documented −1 sentinel remains valid.
* On TP2, depths 0, 1, 2 and 3 each passed the same-depth replay. In a second test with four prompts and reversed request order, built-in MTP0 matched hosted MTP0 and built-in MTP3 matched hosted MTP3. Switching from 0 to 3 changed output tokens at zero-based offsets 22, 3, 31 and 38 on **both** engines. Static placement left two of four differences with i4r and two of four with BF16 KV. Keep MTP off by default. These comparisons cannot prove state rollback for each speculative branch. See [contract data](contract.json).

## Cache screening

[Online and offline samples](cache.json) answer separate questions. The online experiment used two identical 32K prompts per format on the built-in service, one warm-up and one launch per format. Reported rates are arithmetic means, acceptance pools accepted and submitted tokens. Different continuations and fixed launch order limit the comparison.

| Online KV | Prefill tok/s | Decode tok/s | MTP acceptance |
|---|---:|---:|---:|
| i4r | 16.19K | 279.83 | 55.64% |
| seal-a | 15.70K | 269.52 | 53.61% |
| seal-b | 13.89K | 259.29 | 54.32% |
| seal-d | 13.38K | 240.90 | 46.57% |

These three experimental HIP paths use rotated scalar codes, with block centering in B and D. In a separate [CPU CPTC16 experiment](../../../benchmarks/kv.py), four real QSA captures from layers 0 and 10 at 8K and 32K were replayed with the oldest 128 selected tokens compressed and all other selected tokens left at BF16. The compressed slice carried 51.19% of the attention mass on average. Mean attention-output relative L2 was 12.87% for K4/V4 and 23.30% for K4/V2. Both used a channel-axis cyclic trellis without a protected sink. The fixture is too small and the error too large to promote an online CPTC KV path. i4r remains the default.

### Calibrated projection coverage

The [rank replay](../../rank_replay.py) used 15 pairs of calibrated Gate/Up and Down experts from five blocks. With synthetic router scores and hidden states, test sizes were 1, 2, 4, 16, 64 and 256 tokens. Both ranks had the same sorted order. Their Gate/Up halves, transformed A8 activations and scales recombined bit-exactly. The largest relative L2 between summed BF16 rank contributions and the full TP1 routed result was 0.002460 (rounded up). Separate BF16 rounding affects this sum. The experiment does not replace the full-service routing workload.

The four-client smoke test at 8K also passed with TP2 and MTP3. It returned 133 completion tokens in 0.326 s during a single concurrent burst, after startup. This test checks isolation and availability. It provides no sustained throughput estimate.

### Calibration reproducibility

A fresh run used the same seed 3540, 32 sequences of 256 tokens, batch 2 and 16 threads. Calibration IDs and BF16 reference logits were byte-identical. The new run emitted 194 Gram files for 41 blocks, including 67 individual Down statistics. In total 112 files matched byte for byte. The other 82 matched in headers and had maximum relative L2 of 1.56 × 10⁻⁷ (rounded up). Re-encoding five Down projections through the calibrated GPU quantizer with those fresh inputs reproduced three of five code-and-scale payloads. Blocks 0 expert 0 and 39 expert 23 differed in 17,418 and 8,075 bytes out of 532,496. The cache reconstruction and quality results use the original calibration. The CLI now pins input hashes for resumed conversions.

## Additional near-1M inputs

An [additional run](extended.json) used the later experimental-cache build (`with_seal` in the artifact list) with i4r enabled, the reassembled checkpoint and the original TP2 protocol on cards 5 and 6. The English and retrieval prompts had 1,048,256 input tokens each. Both started on fresh servers in A–N–N–A order with 8K controls. Median prefill was 9.99K tok/s for A and 9.88K tok/s for N. Median decode was 85.38 and 91.09 tok/s respectively. N took 106.35 s to first token and 107.88 s end to end. The paired speed ratios were 98.83%, 106.74% and 99.07% for prefill, decode and inverse wall time. There are only two pairs. This measures completion performance without scoring retrieval accuracy.
