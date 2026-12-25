# Direct kernel experiments on gfx1201

These variants are opt-in. The Rust scheduler, C ABI, checkpoint, MAD Gate/Up,
CPTC4 Down and i4r cache layout are unchanged. Use a new engine to change an
option. See the [R9700 measurements](../../benchmarks/results/20261225-direct-registry/README.md)
for device tests, per-arm output checks and the limits of the timing data.

## Dispatch controls

| Control | Implementation | Scope and fallback |
|---|---|---|
| `RCPTC_GU_REUSE=1` | Quantize each 2048-channel token once. The inverse routing map selects the token for each sorted row. Protected BF16 experts read that same original token. | TP1 and local experts. The TP2 owner path already distributes per-token inputs. Down keeps its own eight rows. |
| `RCPTC_TRUNK_ROWS=512` | Run causal trunk slices in order within each layer, retaining all FFN inputs until the grouped MoE dispatch. Shift the KV cursor and DFlash tap offset for each slice. | 128, 256, 512 or 1024. `--chunk` sets the outer limit, up to 4096 with slicing or auto. More rows increase scratch and peer memory. Verification and independent decode requests bypass slicing. |
| `RCPTC_REGISTER_DOWN8=1` | Extract paired CPTC states, reverse the packed bits and select four signed bytes with register permutations. Feed the result to the RDNA4 INT8 WMMA tile. | Local Down with eight verified target rows. The hardware tile is 16×16. Store only live routed rows. TP2 cached shards keep their existing kernels. |
| `RCPTC_HC_PACK=1` | Combine residual injection, four RMS reductions, BF16 rounding, and one per-token INT8 scale and pack when Down is W8. Preserve the unrounded channels for collapse. | BF16 keeps its precision. `RCPTC_INT8=hc` opts into W8 for short rows. Add `RCPTC_HC_PREFILL_I8=1` to extend W8 Down to prefill. Compare packed and split implementations at the same precision. |
| `RCPTC_QSA_PAIR=1` | Hash complete four-token groups into a 1024-slot shared table for two adjacent queries. Reuse K at matching IDs even at different ranks. Share V at the same position to preserve FP32 accumulation order. | Within one sequence and query tile. Each query retains its own softmax, ordered IDs and partial tail. Split attention heads retain their separate path. |
| `RCPTC_DFLASH_WIDTH=6` | Verify one anchor and five draft candidates. Reduce the low-bit head to five rows. Select 4, 2 or 1 for the final short budget. | DFlash2 accepts 4, 6 or 8. Set `RCPTC_WIDE_VERIFY=1` for the wide vocabulary path. The default bidirectional draft trunk still needs all eight masks/positions. The existing causal mode can run six physical draft rows. |
| `RCPTC_DRAFT_Q2=1` | Encode 128 values per FP32 scale, with three assignment and fitting passes over levels −3, −1, +1 and +3. Decode four values per byte for signed dot products. | Proposal projection only. Takes precedence over draft Q4. The target verifier and the DFlash sidecar remain unchanged. |
| `RCPTC_REGISTRY=auto` | Resolve shape and ownership rules, then compare baseline and eligible kernel sets on live DFlash calls. Track committed output per unit time separately for widths 1, 4, 6 and 8. | Only precompiled paths. Freezes each graph by kernel set and width. Overrides of 0 or 1 win within supported shapes. No automatic W2 or precision change. |

The [registry](../../src/direct/kernel_registry.hpp) samples two calls per arm
before preferring the lower moving average of verification latency. It probes
the alternative every 16 calls of a width. It excludes graph construction and
never replays a trial solely for tuning. Request-local history starts empty.
Existing prefix shortening is bypassed with fixed widths or auto. The full draft
budget can still suppress dynamic width selection. The prefill heuristic uses
512-row trunk slices when temporary expert staging is available or the outer
chunk exceeds 1024. Every causal slice completes before its successor.

## Reproduce

Build the standard Direct package following the [project guide](../../README.md).
Run the HIP unit tests in a separate test-enabled build on an allocated device.
The new [device tests](../../tests/direct_gpu.hip) compare the two GU mappings,
eight occupied Down rows, HC normalization and quantization, W2 and W4 logits,
six-row projections, and QSA group permutations, tails, and odd tile lengths.

The matrix runner defaults to printing its plan. Set the environment variables
below to local files. Each input line contains a whitespace-separated prompt of
token IDs. Use a fresh output directory for each invocation.

```bash
python3 benchmarks/direct_kernel_matrix.py --tp 1
python3 benchmarks/direct_kernel_matrix.py --binary "$DIRECT" --model "$MODEL" \
  --draft "$DRAFT" --ids "$IDS" --context 131200 --max-new 128 \
  --tp 1 --arms base gu trunk1k trunk2k eight register six four hc i8 pack pair w2 auto \
  --audit --repeat 1 --out runs/verify-128k --run
```

Run again without `--audit` for timing, using `--repeat 3` and a separate
directory. Explicitly select the visible devices before launching. For near
1M use 1,048,448 input IDs and `--context 1048576`. The TP1 matrix enables
arena staging at that capacity. For TP2 omit the two local-only arms.
The matrix clears inherited RCPTC options. The plan records all applied
options, run order and the input digest. Each round has two baseline processes.
The order reverses on alternate passes. Outputs include per-request samples,
first divergent token, stop reason in the raw replies, median rates, relative
ranges and matched-control checks. Inspect the trace logs for width counts,
verification time, draft time and commit time. Each process starts cold.
Keep timing runs separate from greedy replay and tracing.

The `i8` arm changes precision and can change outputs. Use it as the control for
`pack`. Use `eight` as the control for `register` and `six`. Treat any mismatch,
unstable baseline, unexpected EOS or incomplete code task as a reason to
investigate before changing a default.

## Large prefill blocks

Use a 512-row trunk with up to 4096 rows of routed work. This preserves
the router and shared expert GEMM shapes of the 512-row baseline. Larger
GEMMs there changed routing in a previous revision. The input arena holds
the token IDs and BF16 PLE inputs for the whole block. The loader releases
conversion storage before the engine allocates its persistent state.

```bash
python3 benchmarks/direct_kernel_matrix.py --binary "$DIRECT" --model "$MODEL" \
  --draft "$DRAFT" --ids "$IDS_128K" --context 131200 --max-new 128 \
  --tp 1 --arms base trunk2k pair2k trunk4k --repeat 1 --out runs/split-128k --run
```

For a single long trial use the exact environment in the archived plan.
For example, pass `--chunk 4096` and set `RCPTC_TRUNK_ROWS=512` on top of the
Direct baseline. Add `RCPTC_ARENA_PREFILL=1` for TP1 near 1M. Allow memory
for the draft, graph captures, KV and temporary storage. A 32 GiB card
leaves little headroom in that configuration.

## Validation on 2026-12-25

* The ROCm 10.1 release build targets gfx1201. The 27 host tests and five
  Rust tests passed. Both GPU test binaries passed on a physical R9700,
  including the checks for the experimental HIP paths.
* A host emulation of the packed register lookup covered every 16-bit state
  and two Down experts per layer. All 83,886,080 decoded weights matched
  the CPU codec. The register kernel compiled to INT8 WMMA, 101 VGPRs and
  zero private bytes. The table variant used 100 VGPRs. Neither register
  counts nor host comparisons predict a throughput gain.
* The [head reconstruction check](../../benchmarks/direct_head_error.cpp)
  covered 508,559,360 weights in the Qwen4-35B-A3B group-128 affine output
  projection after BF16 expansion. The target LM head is retained in both
  cases. These numbers describe only the extra draft projection.

| Draft head | Packed weights and scales | Relative L2 error |
|---|---:|---:|
| W4A8 | 257.66 MiB | 12.47% |
| W2A8 | 136.41 MiB | 37.07% |

```bash
cmake --build "$BUILD" --target direct-head-error
OMP_NUM_THREADS=4 "$BUILD/direct-head-error" "$MODEL"
```

Keep W4 as the proposal baseline. On one 2,112-token input, W2 reduced
the mean number of committed tokens per speculative round from 2.14 to
1.82 and the median decode rate from about 49 to 43.30 tok/s. Other
workloads still need evaluation.
