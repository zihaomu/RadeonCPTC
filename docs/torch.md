# ROCm PyTorch inference

The optional [binding](../python/radeoncptc.py) loads the native library with ctypes. It uses native file validation and repacking. There is no separate PyTorch extension to compile. Use ROCm PyTorch and the HIP build of RadeonCPTC.

This example uses two TP2 Down expert shards from the same rank. It demonstrates the sorted input interface. The caller supplies INT8 activations in the weight basis and the FP32 scales for each 128-column group. The activation must already include the appropriate FWHT when using the calibrated Qwen4 shards. The toy activations below exercise the interface only.

```bash
python3 integrations/radiance/export_expert.py "$CPTC_MODEL" e0.rcptc --expert 0
python3 integrations/radiance/export_expert.py "$CPTC_MODEL" e1.rcptc --expert 1
PYTHONPATH=python python3 - <<'PY'
import torch
from radeoncptc import RoutedDown
with RoutedDown(["e0.rcptc", "e1.rcptc"], library="./build-hip/librcptc_hip.so") as layer:
    # Three rows go to expert 0 and five to expert 1.
    positions = torch.tensor([0, 3, 8], dtype=torch.int32, device="cuda")
    x = torch.randint(-127, 128, (8, 256), dtype=torch.int8, device="cuda")
    xs = torch.full((8, 2), .01, dtype=torch.float32, device="cuda")
    y = layer(x, xs, positions)
    print(y.shape, y.dtype)
PY
python3 tests/torch_binding.py build-hip e0.rcptc e1.rcptc
```

ROCm PyTorch uses the `torch.cuda` API for HIP. The binding enqueues on the current PyTorch stream. It accepts only contiguous inference tensors on the plan device. The caller must provide a valid sorted prefix sum with first entry zero, last entry equal to the row count and no decreasing offsets. Values are trusted to avoid a device-to-host synchronization. Use separate, non-overlapping arrays.

For graph capture, allocate `buffers = layer.allocate(rows)` before capture and pass them as the fourth argument. Keep the layer and all input and output tensors alive for every replay. Each new call with the same buffers overwrites the previous output. Destroy graph instances before exiting the context manager. Exiting waits for the device and releases the plan. See [the graph test](../tests/torch_binding.py).

## Complete routed branch

Run `python3 tests/moe.py build-hip` with one visible gfx1201. The test builds deterministic, temporary CPTC4 matrices, decodes them on the CPU, and compares each GPU stage with dense FP32. It covers both rank-local shapes, a zero token, tied logits, idle experts and multiple 16-row runs. It needs no checkpoint.

`MoE(gate_up, down, tp, device, library)` takes lists of 8–256 RCPTC files in expert order. A TP2 rank stores its own 256 Gate rows followed by the corresponding 256 Up rows. Its Down file uses those same 256 columns. TP1 doubles both widths. Pass contiguous BF16 token rows and floating router logits. Stable descending order breaks ties by expert index. The eight selected logits are softmax-normalized. The module returns the weighted routed FP32 contribution in token order. Add the shared expert and reduce rank contributions outside this API. With `trace=True`, the second return value exposes routing, transformed A8 inputs and intermediates for diagnosis. Close the plan after all consuming streams finish.

The HIP kernels fuse Gate activation, multiplication, FWHT128 and A8 conversion, then combine eight BF16 outputs in FP32. Sorting and gathering use PyTorch. These tests isolate implementation error from quantization error. They do not establish a benefit from converting the production Gate/Up weights.
