# RadeonCPTC 1.0.0-dev · installed runtime

2026-12-22 · [Setup and commands](../../../docs/runtime.md) · [Earlier builds and quality](README.md) · [Package manifest](release.json) · [Numerical checks](verdict.json)

**Development build.** Tested on one host with Linux 7.0.0-44-generic, amdgpu 7.1.9.31600000, ROCm 10.1, 503 GiB host memory and 32 GiB Radeon AI PRO R9700 cards (gfx1201). The TP2 pairs had bidirectional peer access. The program links a pinned derivative of Radiance. The model was reassembled from the IQR-V4 parent and calibrated CPTC Down cache. Full BF16 conversion and validation of that fresh model remain open.

## Packaged engine vs stock

A used the unmodified Radiance engine and official Qwen4-35B-A3B IQR-V4. N used the extracted built-in engine and a byte-verified reconstruction of the earlier CPTC Down checkpoint. Both used TP2, batch 1, a 1M window, WHT6, MTP3, i4r, expert tiering, 2K chunks, no prefix reuse, greedy sampling and natural EOS capped at 256 tokens. The early installer was built from [435573f](https://github.com/zihaomu/RadeonCPTC/commit/435573f). The later [fcaacba](https://github.com/zihaomu/RadeonCPTC/commit/fcaacba) quantizer fix changed the CLI and checkpoint code. The [earlier package](initial-package.json) and [updated package](release.json) contain byte-identical native engine, converter and device probe files. The timing harness launches the engine directly.

| Input | Pairs | A prefill | N prefill | A decode | N decode | N TTFT | N wall |
|---|---:|---:|---:|---:|---:|---:|---:|
| 8K | 16 | 16.63K | 16.84K | 283.58 | 283.97 | 0.49 s | 1.06 s |
| 128K | 16 | 15.09K | 15.32K | 265.71 | 268.50 | 8.59 s | 9.18 s |
| Near 1M | 2 | 9.98K | 10.07K | 90.74 | 93.36 | 104.26 s | 106.67 s |

Rates are arm medians in tokens/s. Each suite used A–N–N–A starts. [Per-request results](packaged.json) give medians of paired speed ratios and two separate start estimates. End-to-end speed uses A wall time divided by N wall time. The intervals resample prompts, so they exclude independent host-level variance. The near-1M group used two prompts of 1,048,256 tokens each. Other work, including a quantizer recovery test, shared this host. A small change around parity is inconclusive.

| Input | Prefill | Decode | End to end |
|---|---:|---:|---:|
| 8K | 101.03% [99.44%, 101.79%] | 100.35% [96.46%, 103.20%] | 103.03% [96.91%, 105.65%] |
| 128K | 101.32% [101.05%, 101.64%] | 100.52% [97.80%, 104.28%] | 102.20% [101.46%, 103.27%] |
| Near 1M | 100.91% | 102.65% | 100.64% |

All nine headline medians met the target in this run. All three 8K intervals and the 128K decode interval cross 1.00. At 8K, dividing arm median wall times would reverse the paired result. The two extra 8K control prompts on the long-context cards yielded 101.63% prefill, 98.41% decode and 98.32% inverse wall time. These controls are kept separate. The [strict numerical check](../../acceptance.py) exits 1 because speed remains uncertain and two quality bounds miss their budgets.

Including two short controls on the long-context cards, 36/36 stock and 36/36 candidate samples matched the earlier run in input and output hashes, output length, submitted and accepted draft counts and per-position counts. The two quantizations can generate different continuations. The same-checkpoint replay on 32 documents also reproduced all four scoring files for 8,192 target positions. The historical top-1 and GSM8K confidence bounds remain outside the specified non-inferiority budgets. The packaged run does not include a new GSM8K evaluation. Greedy output agreement across MTP depths remains unresolved. The product defaults to MTP0.

## Startup and memory

[Resource observations](resources.json) use the elapsed time between creation of a fresh server log and capture of server information, including readiness polling. File caching varied. This is a process restart measurement. The values below include approximately 250 ms device-wide VRAM samples taken after readiness until the final server log write. Sampling can miss brief peaks. The short suite used physical GPUs 0 and 1. The long suite used 5 and 6.

| Start | Ready (s) | First card peak GiB | Second card peak GiB |
|---|---:|---:|---:|
| short-1-A | 16.02 | 15.84 | 15.75 |
| short-1-N | 17.01 | 15.84 | 15.75 |
| short-2-N | 15.03 | 15.84 | 15.75 |
| short-2-A | 16.02 | 15.84 | 15.75 |
| long-1-A | 20.02 | 15.75 | 15.75 |
| long-1-N | 17.02 | 15.75 | 15.75 |
| long-2-N | 17.02 | 15.75 | 15.75 |
| long-2-A | 16.01 | 15.75 | 15.75 |

## Isolated service and recovery

The new local container ran without a network, source tree, build output or plugin mounts. It received two read-only checkpoints. The test harness ran inside the container on loopback. TP1 loaded the original IQR checkpoint and the CPTC checkpoint. TP2 validated the near-1M configuration and served the CPTC checkpoint. Tests exercised model enumeration, text, chat, streamed usage, invalid limits, oversize prompts, client disconnects and four concurrent sequences.

The [scheduled traffic test](../../../tests/traffic.py) issued eight groups of eight requests on each configuration at 8K with four server slots. One client in each group disconnected on the first token and another paused 25 ms between events. The input sizes were 256, 2K and 6K. TTFT and total latency are client observations for complete responses. Throughput counts only completed output tokens over the entire scheduled interval, including gaps. Queue and running maxima are samples. TP1 used MTP0 and TP2 used MTP3, so the rows cannot measure TP scaling.

| Mode | Complete | Planned disconnects | Peak waiting | Peak running | TTFT p50 / p95 ms | Wall p50 / p95 ms | Window tok/s |
|---|---:|---:|---:|---:|---:|---:|---:|
| TP1 | 56 | 8 | 6 | 4 | 1374.6 / 1776.3 | 1711.3 / 2228.0 | 103.6 |
| TP2 | 56 | 8 | 4 | 4 | 769.5 / 949.4 | 919.0 / 1086.4 | 115.1 |

Both returned to zero in-flight, waiting and running requests and zero live KV tokens and bytes. A fixed prompt reproduced its token IDs after the bursts. This short exercise cannot establish long-term stability or recovery from a lost GPU.

## Conversion and packaging

With the updated CLI, the real BF16 conversion was interrupted after 14 journal entries. On restart, 14 entries were reused and the journal grew to 34. The partial run reached the n-gram table and other quantized weights. It did not yet reach a Down expert. The incomplete test model was rejected by deep inspection and removed. The source BF16 files, calibration and installed model were left intact. This exercise validates partial progress and resumption only.

The local archive `radeoncptc-1.0.0-dev-gfx1201-fcaacba.tar.gz` has SHA-256 `345adec44c4fc5c303bd227e33f0d91b0b2d883b486928fc95c1fd9271ee758e`. Repacking the extracted tree gave identical bytes. This test excludes independent compiler rebuilds. No model weights, production tag or public image were published.
