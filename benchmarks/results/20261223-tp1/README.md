# Qwen4-35B-A3B on one and two R9700s

[TP1 measurements](measurements.json) · [TP2 measurements](../20261222-full/paired.json) · [Checkpoint](../20261222-full/conversion.md) · [Runtime](../../../docs/runtime.md)

| Context | GPUs | Prefill | Decode | TTFT | End-to-end |
|---|---|---:|---:|---:|---:|
| 8K | TP1 | 9.75K tok/s | 227.01 tok/s | 0.84 s | 1.48 s |
| 8K | TP2 | 16.85K tok/s | 281.51 tok/s | 0.49 s | 0.95 s |
| 128K | TP1 | 8.95K tok/s | 212.67 tok/s | 14.68 s | 15.57 s |
| 128K | TP2 | 15.29K tok/s | 268.74 tok/s | 8.61 s | 9.17 s |
| Near 1M | TP1 | 6.86K tok/s | 85.58 tok/s | 153.05 s | 155.36 s |
| Near 1M | TP2 | 10.07K tok/s | 94.33 tok/s | 104.26 s | 106.84 s |

## Measurement protocol

- Radeon AI PRO R9700 (gfx1201, 32 GiB), ROCm 10.1, RadeonCPTC package `fcaacba`. The model and inference engine hashes match the [full BF16 conversion](../20261222-full/provenance.json). The checkpoint uses 10,230 CPTC4 Down projections and MAD Gate/Up, with ten protected BF16 experts.
- Both series ran on the same shared host in separate sessions. TP1 used one card on 2026-12-23. TP2 used two cards with WHT6 on 2026-12-22. Each input length was measured across two service starts per configuration.
- One request at a time, 1,048,576-token window, 2,048-token chunks, i4r KV, fixed MTP3, prefix reuse disabled. Expert tiering and host-resident n-gram tables were enabled. Greedy generation stopped at EOS or 256 output tokens. Service startup and warmups are excluded.
- Each prompt's token digest matches across TP1 and TP2. The [prompt generator](../../mtp_prompts.py) covers Chinese, English, code and retrieval. For each block in [the schedule](../../summarize.py), TP1 ran the eight `short` cases at 8,192 and 131,072 tokens, then the two `windows` cases at 1,048,256 tokens. TP2 data are the `N` rows of `short-8192`, `short-131072` and `windows-1048256`.
- The [client](../../run_mtp.py) checks input length, cached tokens, completion length, finish reason and speculative counters. Prefill, decode and time to first token (TTFT) come from the service. End-to-end time uses the client's monotonic clock through stream completion. Each column is a separate median. Output lengths vary.

## Responses reaching the 256-token limit

| Input | Requests per configuration | TP1 | TP2 |
|---|---:|---:|---:|
| 8K | 16 | 1 | 1 |
| 128K | 16 | 1 | 0 |
| Near 1M | 4 | 1 | 3 |

The near-1M test leaves 320 positions in the configured window. It covers single requests only. The four long prompts are a small sample and capped responses can be incomplete.
