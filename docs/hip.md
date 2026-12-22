# Grouped W4A8 projection

The initial operator implements one rank of Qwen4 MoE Down on gfx1201. It also works as a dense layer with one expert. N=2048, K=256, E=1…256. These dimensions are checked at plan construction.

1. Load one CPTC4 Tensor per expert. Concatenate their `device_words()` and `device_scales()` separately in expert order. Copy to device memory. One expert needs 262,144 bytes of codes and 8,200 bytes of scales. The 63-entry lookup table lives in the kernel.
2. Build a host prefix sum of E+1 sorted row offsets. Repeated offsets represent empty experts. Call `rcptc_create` once per routing histogram, outside graph capture. Plans borrow both device allocations.
3. Enqueue `rcptc_run` on the same device. Supply int8 rows grouped by expert, one FP32 activation scale per 128 values and a distinct BF16 output. Minimum byte alignment is 16 for weights and output, 8 for input, 4 for scales. Weight and activation strides are fixed. No allocation occurs in this call. Check launch status and subsequent stream synchronization.
4. Synchronize all uses, destroy graph instances, destroy the plan and free the buffers. An application with dynamic routing can use the shared wave code with a device-side routing map, as in the host adapter.

Each output is the dot product with the decoded INT8 levels in each K group, weighted by group and activation scales, then multiplied by the row scale. Small batches use wave32 dot4 for runs of one or two and WMMA for longer runs. Mapped prefill runs share the decoded weights across up to eight tiles. The fast path uses a biased integer accumulator and FP32 correction consistent with Radiance. Rounding can differ from a scalar floating-point reference for arbitrary scales. The graph test uses exactly representable products to catch every misplaced element. Rotation, routing, reduction between GPUs and token generation belong to the caller.
