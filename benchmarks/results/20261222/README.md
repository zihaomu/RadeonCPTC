# Qwen4 on two Radeon AI PRO R9700 cards

Measured on 2026-12-22, ROCm 10.1, gfx1201, Linux. [Method and commands](../../README.md) · [All pairs](service.json) · [Operator samples](down.json).

## Hosted generation

A is the official Qwen4-35B-A3B IQR-V4 baseline. N uses the calibrated CPTC4 Down model and the RadeonCPTC HIP core. Both use the same pinned Radiance host revision. The candidate changes 10,230 non-protected routed Down weights across 40 blocks. The embeddings, attention, Gate/Up, ten protected BF16 experts, MTP and KV format stay fixed. Independent serving remains future work.

Both arms use TP2, batch 1, WHT6, i4r KV, MTP3, expert tiering, chunk 2048, no prefix cache and up to 256 generated tokens with natural EOS. The nominal window is 1,048,576. Near 1M uses 1,048,256 input tokens. The two suites ran concurrently on separate GPU pairs on a shared machine. Short runs used cards 0/1 and long runs used 5/6. GPU clocks and other host activity were not controlled.

| Input | Arm | Prefill tok/s | Decode tok/s | TTFT s | E2E s | Generated total | Accepted drafts | ms/decode step |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| 8K | A | 16,774.3 | 282.49 | 0.491 | 1.039 | 2731 | 54.34% | 9.248 |
| 8K | N | 16,863.4 | 283.85 | 0.489 | 1.032 | 2677 | 54.93% | 9.400 |
| 128K | A | 15,122.8 | 265.32 | 8.710 | 9.329 | 2766 | 53.95% | 9.657 |
| 128K | N | 15,275.4 | 267.81 | 8.622 | 9.214 | 2566 | 54.21% | 9.648 |
| Near 1M | A | 10,040.2 | 90.73 | 104.579 | 106.737 | 389 | 54.05% | 28.189 |
| Near 1M | N | 10,087.7 | 93.29 | 104.063 | 106.467 | 443 | 55.42% | 28.066 |
| 8K long-pair control | A | 16,787.6 | 279.81 | 0.491 | 1.137 | 368 | 55.07% | 9.232 |
| 8K long-pair control | N | 16,921.3 | 275.29 | 0.487 | 1.155 | 373 | 53.15% | 9.224 |

Rates and latencies above are medians, the draft fraction and step time use aggregate counts. Each prompt can end at a different length. The next table gives the median of paired N/A throughput ratios and A/N wall-time ratios. Brackets show descriptive 95% prompt bootstrap intervals. The two long pairs do not estimate a population interval. The 8K control on the other pair is kept separate.

| Input | Pairs | Prefill × | Decode × | Inverse E2E × | Decode by start, AN / NA |
|---|---:|---:|---:|---:|---:|
| 8K | 16 | 1.0051 [0.993, 1.015] | 0.9973 [0.968, 1.027] | 1.0281 [0.938, 1.050] | 1.0007 / 0.9807 |
| 128K | 16 | 1.0131 [1.004, 1.014] | 1.0034 [0.970, 1.041] | 1.0147 [1.011, 1.021] | 0.9830 / 1.0202 |
| Near 1M | 2 | 1.0047 | 1.0258 | 1.0025 | 0.9859 / 1.0657 |
| 8K long-pair control | 2 | 1.0081 | 0.9824 | 0.9793 | 0.9597 / 1.0051 |

The release target requires all three paired ratios to reach 1.00× in each target context. This run does not establish that target. Different natural answer lengths and MTP acceptance affect decode and wall time. The intervals omit between-start and between-machine uncertainty.

Across 36 paired requests including the two controls, 36/36 A and 36/36 N results matched the corresponding prior run with the same weights on prompt hash, output-token hash, output length, proposal counts and per-position acceptances. The earlier CPTC implementation also matched the new hosted plugin on 10 regular and 7 padded BF16 projection fixtures. This checks regression against the same weights. The experiment does not assess quality against BF16 or require matching generated text between quantizations.

## Single-card Down projection

A is the stock W4NL plugin, N the native hosted plugin and S the standalone library. Fixed top-8 assignments with synthetic operands, 256 physical experts per arm. Each row pools 18 paired HIP event rounds on one card, two independent nine-round launches with 32 pointer rotations per round. The GPU2 compact and padded runs were interleaved in reverse order. GPU0 used recorded routes, uniform routes, uniform routes and recorded routes. The 257-token routing captures were concatenated for the replay, so these are controlled shapes and not live generation latencies.

| Routing and card | Tokens | A µs | N µs | S µs | N vs A | S vs A |
|---|---:|---:|---:|---:|---:|---:|
| Recorded, GPU0 | 1 | 7.983 | 6.829 | 7.367 | 1.0993× | 1.0850× |
| Recorded, GPU0 | 4 | 14.055 | 13.303 | 13.696 | 1.0321× | 1.0273× |
| Recorded, GPU0 | 257 | 87.480 | 67.672 | 68.569 | 1.2819× | 1.2699× |
| Recorded, GPU0 | 2048 | 329.785 | 296.152 | 295.454 | 1.1167× | 1.1170× |
| Uniform, GPU0 | 1 | 7.703 | 6.865 | 7.153 | 1.1098× | 1.0764× |
| Uniform, GPU0 | 4 | 13.447 | 13.258 | 13.663 | 0.9973× | 0.9948× |
| Uniform, GPU0 | 257 | 138.280 | 105.990 | 108.025 | 1.2940× | 1.2846× |
| Uniform, GPU0 | 2048 | 327.905 | 294.725 | 295.132 | 1.1054× | 1.1070× |
| Recorded, GPU2 | 1 | 7.959 | 6.828 | 7.299 | 1.0999× | 1.0935× |
| Recorded, GPU2 | 4 | 13.905 | 13.103 | 13.434 | 1.0280× | 1.0226× |
| Recorded, GPU2 | 257 | 83.558 | 65.346 | 66.308 | 1.2758× | 1.2578× |
| Recorded, GPU2 | 2048 | 332.764 | 296.007 | 297.054 | 1.1159× | 1.1153× |
| Recorded padded, GPU2 | 1 | 7.932 | 6.812 | 7.239 | 1.1070× | 1.0983× |
| Recorded padded, GPU2 | 4 | 13.868 | 13.116 | 13.434 | 1.0255× | 1.0295× |
| Recorded padded, GPU2 | 257 | 83.889 | 65.621 | 66.266 | 1.2758× | 1.2654× |
| Recorded padded, GPU2 | 2048 | 333.443 | 297.262 | 297.905 | 1.1169× | 1.1179× |

N and S matched every BF16 output in all ten shapes on the first pointer table of each run. The first benchmark prototype allocated two copies of S's physical expert bank. Correcting it to use a single bank changes cache reuse. The table uses only the corrected setup. All arms omit routing selection and sorting, include map kernels where used and exclude the rest of the model. These numbers cannot be used to infer full-model speed.

## Identity

- Radiance host at `5a82446fe12c2f2e0b0cd4c9d87d6bc9dbd713c9`.
- Service harness and adapter at RadeonCPTC `27d64a112ab0880e0d1c22fb02ec0d9c75fdb3c1`. The indexed operator comparison uses `e9a35f8d599211a1cc1c6abb00e474e5a3bf8a5f`.
- ROCm image ID `sha256:81ecc42c4215f48f19da0afd96deff692ee6da6799c907a3172d5dbc967d4298`. Host GCC 14, HIP release build.
- A model SHA-256 `d8cf7e224461c9fca8ec0bb732eef5b2ecfcd43029670290712ce89ff39e57e0`.
- N model SHA-256 `9fc70c50ac001b67e9a0ca769325d5399438123b030e562deaae46c14380700d`.
- Raw prompts, model-derived routes, weights and server logs stay outside the repository.
