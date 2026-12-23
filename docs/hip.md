# Grouped W4A8 projection

The initial operator implements one rank of Qwen4 MoE Down on gfx1201. It also works as a dense layer with one expert. N=2048, K=256, E=1…256. These dimensions are checked at plan construction.

1. Load one CPTC4 Tensor per expert. Concatenate their `device_words()` and `device_scales()` separately in expert order. Copy to device memory. One expert needs 262,144 bytes of codes and 8,200 bytes of scales. The 63-entry lookup table lives in the kernel.
2. Build a host prefix sum of E+1 sorted row offsets. Repeated offsets represent empty experts. Call `rcptc_create` once per routing histogram, outside graph capture. Plans borrow both device allocations.
3. Enqueue `rcptc_run` on the same device. Supply int8 rows grouped by expert, one FP32 activation scale per 128 values and a distinct BF16 output. Minimum byte alignment is 16 for weights and output, 8 for input, 4 for scales. Weight and activation strides are fixed. No allocation occurs in this call. Check launch status and subsequent stream synchronization.
4. Synchronize all uses, destroy graph instances, destroy the plan and free the buffers. An application with dynamic routing can use the shared wave code with a device-side routing map, as in the host adapter.

Each output is the dot product with the decoded INT8 levels in each K group, weighted by group and activation scales, then multiplied by the row scale. Small batches use wave32 dot4 for runs of one or two and WMMA for longer runs. Mapped prefill runs share the decoded weights across up to eight tiles. The fast path uses a biased integer accumulator and FP32 correction consistent with Radiance. Rounding can differ from a scalar floating-point reference for arbitrary scales. The graph test uses exactly representable products to catch every misplaced element. Rotation, routing, reduction between GPUs and token generation belong to the caller.

## Dynamic expert routing

A plan created with a null host prefix sum holds only the weight descriptors. It is reusable across tokens, batches and graphs. Generate the sorted device prefix sum on the application's stream. Call `rcptc_workspace_size(plan, rows)` once per batch shape. The query returns bytes, zero for a direct decode or SIZE_MAX on invalid input. Allocate distinct 4-byte aligned scratch per concurrent launch if needed. Call `rcptc_run_routed` with that device prefix sum, the sorted inputs and the scratch.

The prefix sum is trusted device data. Supply exactly E+1 int32 values in nondecreasing order with first value 0 and last value M. The library cannot scan arbitrary device data on the CPU during capture. The caller is responsible for those invariants. M is the total routed row count including all experts.

For M ≤ 32 the kernel finds the owner from the device prefix directly. For 33–239 rows with at most 1.5 rows per expert, it uses the same direct path. For other batches a 256-thread scan emits spans on the same stream before the matrix kernel. The launch uses a worst-case grid and guards its inactive slots. The bound follows from summing the per-expert row counts rounded up to 16, 64 or 128. Capture with fixed addresses and M, then change the prefix values and inputs in stream order before replay. No routing copy to the CPU or plan rebuild is needed.

Existing allocations with inter-expert padding can use `rcptc_create_strided`. The weight stride is in 32-bit words, the scale stride in floats. The stride changes the location of the next expert. The layout within an expert is unchanged. Keeping both planes compact remains the default.

For non-contiguous expert allocations, use `rcptc_create_indexed` with two host arrays of device addresses. Both arrays are copied at creation. This lets several weight plans point to the same physical expert data in different orders. The application owns the device data and must retain it through all graph replays.

## Additional Qwen4 shapes

The 2048×256 fast path above remains the TP2 Down implementation. The library now also accepts TP1 Down (2048×512) and TP1/TP2 Gate+Up (1024×2048 and 512×2048). A merged projection holds the Gate rows before the corresponding Up rows. The general kernel uses four waves per workgroup. It looks up the owner of a slot from offsets, starts a run on each expert-relative group of 16, and selects dot4 for a singleton or WMMA for a multi-row run. Its row and group factors have the same order as those used by the fast path.

The [full routed test](../tests/moe.py) also exercises the HIP transform, SiLU multiplication, quantization and weighted reduction. The [rank reconstruction diagnostic](../benchmarks/rank_replay.py) requires real calibrated Gate/Up and Down inputs. The end-to-end Qwen4 profile still keeps the original Gate/Up weights.

## Calibrated Down replay

Build with HIP and testing enabled. Run `rcptc-replay MODEL ROUTES.i32 LAYER` with a trusted RAD v2 checkpoint and at least 64 little-endian int32 route IDs. Choose a layer whose selected experts all use CPTC4. This check uses the first 64 assignments and deterministic A8 activations. It tests the full projection and both K slices on a single device. It does not measure TP2 communications.

The default K=256 fast path can round differently when subtracting its integer bias with calibrated scales. For reproducibility, `rcptc_run_uniform` uses the same unbiased WMMA group accumulation for every run length, including one row, then scales the integer group results. It keeps the default kernel selection unchanged for existing callers.
