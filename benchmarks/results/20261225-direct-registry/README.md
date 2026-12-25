# Direct kernels on one R9700, 2026-12-25

**A 512-row trunk with 4,096 rows of routed expert work cut time to the first
token from 88.77 to 46.98 seconds at 128K.** The two 512-row controls differed
by 0.34% in prefill and 8.82% in decode. The decode observations do not establish
a sustained improvement. All new kernel options remain experimental.

## Long inputs

Qwen4-35B-A3B, MAD Gate/Up, CPTC4 Down, i4r KV, BF16 index, DFlash2 with a W4
proposal projection, HIP graphs, greedy batch 1, ROCm 10.1 gfx1201. One fresh
CLI process per row on physical device 1. Each request prefills its entire
prompt and generates 128 tokens. Rates use all input IDs for prefill and the 127
tokens after the first for decode. Times are engine measurements and exclude
model loading, HTTP and subsequent greedy replay.

| Input | Trunk / MoE | Prefill tok/s | Decode tok/s | First token s | Engine s | Build |
|---|---|---:|---:|---:|---:|---|
| 128K | 512 / 512 before | 1,479.10 | 55.40 | 88.62 | 90.91 | `a72e2a1` |
| 128K | 512 / 2K | 2,448.98 | 55.21 | 53.52 | 55.82 | `a72e2a1` |
| 128K | 512 / 512 after | 1,474.15 | 50.72 | 88.91 | 91.42 | `a72e2a1` |
| 128K | 512 / 2K + paired QSA | 2,278.16 | 55.28 | 57.53 | 59.83 | `a72e2a1` |
| 128K | 512 / 4K | 2,789.83 | 56.17 | 46.98 | 49.24 | `67354a9` |
| Near 1M | 512 / 512 historical | 1,188.20 | 47.83 | 882.38 | 885.04 | `f4778cc` |
| Near 1M | 512 / 4K | 1,940.77 | 58.47 | 540.22 | 542.39 | `aa15b1b` |

The first three rows form an A/B/A check. Grouping at 2K improved prefill by
65.85% against the midpoint. Pairing neighboring QSA queries at the same 2K
width added 4.01 seconds. The 4K run followed a scratch-space fix in a separate
build. Its prefill rate was 1.89× the 512-row midpoint. None of the 128K timings
used phase tracing or replay auditing.

The near-1M results compare two different builds on the same physical device and
input. Both used arena staging, progress reporting, width tracing and greedy
suffix replay. All 128 generated IDs matched the historical record. The
127-token suffix also passed greedy replay. The final 4K run used 1.63× the
historical prefill rate. The prefill progress log shows 2,804.9 tok/s in the
first 128K and 1,524.2 tok/s in the last 130,944 tokens. These rates use elapsed
milliseconds at progress markers. The main table uses request timers.

Both input sizes (131,072 and 1,048,448 IDs) use a warehouse receipt and Python
parsing task. The 128K output includes the correct receipt in the first line and
so does the near-1M output. Neither completed the parser and ten tests within
128 tokens. A separate run with the installed build at 128K allowed 2,048 output
tokens and generated 1,636 (eos). The first 128 IDs matched the timed run. Both
Python blocks parsed and contained a parser and ten test methods. Static
inspection showed that the greedy receipt pattern retains the trailing period
while the single-line test expects it removed. Generated code was never
executed. Matching an earlier output is a regression check. It does not
demonstrate task accuracy. A second GPU was occupied during the TP2 check. This
archive has no new TP2 rate.

## Short ablations

One 2,112-token prompt, 64 generated tokens. Fresh process per variant on
physical GPU 2. Each entry is the median of three calls after one warmup. All
use the same prompt. The first and last controls were independent starts. The
64-token replies did not pass the complete addition function check.

| Variant | Prefill tok/s | Decode tok/s | Committed per speculative round | Engine s |
|---|---:|---:|---:|---:|
| Baseline before | 1,548.0 | 49.02 | 2.14 | 2.655 |
| Per-token Gate/Up input | 1,566.0 | 49.78 | 2.14 | 2.614 |
| Fixed 8, table lookup | 1,529.1 | 37.30 | 2.14 | 3.057 |
| Fixed 8, register lookup | 1,527.1 | 44.37 | 2.14 | 2.813 |
| Fixed 4 | 1,522.7 | 51.41 | 2.14 | 2.671 |
| Fixed 6 | 1,539.0 | 43.27 | 2.14 | 2.829 |
| W2 draft head | 1,517.1 | 43.30 | 1.82 | 2.863 |
| Automatic registry | 1,537.9 | 46.28 | 2.26 | 2.735 |
| HC fusion, BF16 | 1,533.3 | 49.20 | 2.14 | 2.662 |
| Paired QSA | 1,502.9 | 48.03 | 2.14 | 2.699 |
| HC W8 split | 1,522.0 | 60.14 | 2.74 | 2.435 |
| HC W8 fused | 1,528.6 | 59.81 | 2.74 | 2.435 |
| Baseline after | 1,524.7 | 48.97 | 2.14 | 2.666 |

* The register version improved decode by about 19% within the eight-row
  comparison. It still trailed four rows on this prompt. Four, six and eight
  rows accepted 33 drafts out of 85, 141 and 193 proposed, respectively.
  The bidirectional draft trunk retains its eight positions. The six-row
  arm proposes five tokens and verifies six positions including the anchor.
* W2 saved 121.25 MiB on the extra head. Acceptance fell from 33/93 to
  28/100. The target projection remained unchanged. Committed tokens per
  speculative round are `1 + accepted / rounds` and exclude plain greedy steps.
  This matters for the automatic registry, which also chooses one-row steps.
* Both W8 HC paths changed the very first token relative to BF16. They
  matched each other in every call. Their rates apply to a different decoded
  sequence. None of the small BF16 differences justifies a default change.

## Reproduction and negative controls

See the [controls and runner](../../../docs/native-engine/kernel-registry.md).
The [archive](runs.json) includes hashes, flags, counts, microseconds, phase
data when collected and the first differing token (one-based). Verify the
archived counters, rate calculations and recorded output hashes with `python3
benchmarks/results/20261225-direct-registry/verify.py`. The raw prompts, weights
and token sequences are excluded.

* `audit` includes an early split implementation. Both larger chunks drifted
  on token 9 even though their own greedy suffix replays passed. Keeping
  the router and shared expert GEMMs at 512 rows restored equality in
  `fix1`. All 128K replies matched the historical 128 IDs. The matrix
  intentionally fails its equality gate on any differing baseline output.
* `warm` contains the table above. `audit` and `fix1` used instrumentation
  and separate greedy checks. The raw traces are excluded from timing
  comparisons. A greedy suffix check uses the same prefilled state.
* The first attempts at 4K stopped with input arena exhaustion and near-1M
  allocation failure. The input reserve now includes all per-token PLE
  features. The final build releases conversion workspace before KV allocation
  and sizes large TP1 DFlash2 scratch separately. Both failures are excluded
  from successful request times. No service defaults or model files changed.
