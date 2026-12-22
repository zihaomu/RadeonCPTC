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
