# RadeonCPTC

[中文快速开始](README.zh-CN.md) · [Install and serve](docs/runtime.md) · [Runtime evaluation](benchmarks/results/20261222-runtime/README.md) · [Roadmap](ROADMAP.md) · [Milestones](CHANGELOG.md)

**1.0.0-dev** runs Qwen4-35B-A3B on one or two Radeon AI PRO R9700s (gfx1201). The package links the pinned Apache-2.0 Radiance core with native CPTC4 kernels, built-in model and quantization support, and an HTTP service. It needs the system ROCm stack and model files at runtime. See [provenance](THIRD_PARTY.md).

The model path keeps MAD for Gate/Up, converts 10,230 routed Down experts and defaults to i4r KV and MTP0. The standalone [MoE library](docs/torch.md) also supports CPTC4 Gate/Up. Changing speculative depth may change greedy outputs. The release criteria for model quality and all-window performance remain open.

```bash
# From the repository root, with ROCm, the build dependencies and local weights.
git clone --no-checkout --filter=blob:none https://github.com/zihaomu/radiance.git out/upstream
git -C out/upstream fetch origin 5a82446fe12c2f2e0b0cd4c9d87d6bc9dbd713c9
bash runtime/build.sh out/upstream out/build "$PWD/out/prefix"
export PATH="$PWD/out/prefix/bin:$PATH"
export MODEL=/models/qwen4-35b-a3b-cptc4-down.rad
HIP_VISIBLE_DEVICES=0 radeoncptc doctor --model "$MODEL"
radeoncptc inspect "$MODEL" --deep
HIP_VISIBLE_DEVICES=0 radeoncptc generate "$MODEL" "What is the capital of France?"
HIP_VISIBLE_DEVICES=0,1 radeoncptc serve "$MODEL" --tp 2 --context 131072 --port 8000
```

## Serving the freshly converted model on two R9700s

The [full checkpoint evaluation](benchmarks/results/20261222-full/README.md) compares a newly encoded model with stock Radiance IQR-V4. Serving used TP2, batch 1, WHT6, i4r, MTP3, a 1M window and no prefix reuse. Each request stopped naturally or at 256 output tokens. Absolute values are candidate medians. Percentages are medians of per-prompt speed ratios.

| Input | Pairs | Prefill tok/s | Decode tok/s | TTFT | Wall | Prefill / decode / end-to-end speed |
|---|---:|---:|---:|---:|---:|---:|
| 8K | 16 | 16.85K | 281.51 | 0.49 s | 0.95 s | 101.81% / 100.73% / 104.91% |
| 128K | 16 | 15.29K | 268.74 | 8.61 s | 9.17 s | 101.81% / 102.25% / 102.12% |
| Near 1M | 4 | 10.07K | 94.33 | 104.26 s | 106.84 s | 100.90% / 106.54% / 100.63% |

Decode intervals at 8K and 128K include parity. Three of the four candidate completions at 1,048,256 input tokens reached the output cap. [KL and GSM8K](benchmarks/results/20261222-full/quality.md) met their budgets. The initial Top-1 interval was inconclusive. A separate 128-document Top-1 check met the same noninferiority threshold. See the [previous cache-assembled model](benchmarks/results/20261222-runtime/installed.md) for separate measurements.

Research background includes [Computed Permutation Trellis Coding](https://arxiv.org/abs/2611.22019), [QTIP](https://arxiv.org/abs/2406.11235) and [SealKV](https://github.com/Dao-AILab/sealkv-kv-quant-inference).

## Earlier hosted results

On two R9700s, the Qwen4 host with CPTC Down was close to stock Radiance IQR-V4. The table shows **paired median speed** relative to stock. Settings were TP2, batch 1, MTP3, i4r KV, no prefix reuse and natural EOS with a 256-token cap. Higher is faster.

| Input | Pairs | Prefill | Decode | End to end |
|---|---:|---:|---:|---:|
| 8K | 16 | 100.51% | 99.73% | 102.81% |
| 128K | 16 | 101.31% | 100.34% | 101.47% |
| Near 1M | 2 | 100.47% | 102.58% | 100.25% |

Decode intervals at 8K and 128K include 100%. Two near-1M pairs are exploratory. Completion lengths varied between quantizations. These data do not establish a consistent full-model speedup.

The **standalone** HIP library measured 1.085×, 1.027×, 1.270× and 1.117× of stock W4NL Down on GPU0 at 1, 4, 257 and 2048 tokens using recorded expert routes with synthetic operands. Uniform routing at 4 tokens measured 0.995×. See [absolute timings, controls and confidence intervals](benchmarks/results/20261222/README.md).

## CPU quick start

Linux, CMake 3.22+, C++17 and Python 3. OpenMP is optional.

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --parallel
ctest --test-dir build --output-on-failure
python3 -c 'import random,struct; random.seed(7); open("sample.f32","xb").write(struct.pack("<16384f",*(random.gauss(0,1) for _ in range(16384))))'
build/rcptc encode 128 128 4 sample.f32 sample.rcptc
build/rcptc inspect sample.rcptc
build/rcptc decode sample.rcptc reconstructed.f32
```

Use fresh output paths. Input and decoded matrices are little-endian FP32. The [v1 format](docs/format.md) supports 2, 3 and 4 bits. The CPU encoder prioritizes verification over throughput.

## Radeon quick start

Use a ROCm environment with a gfx1201-capable HIP compiler, CMake and a visible R9700. The portable tests run on GitHub Actions. The GPU test runs locally on a real card.

```bash
cmake -S . -B build-hip -DCMAKE_BUILD_TYPE=Release -DRCPTC_HIP=ON \
  -DCMAKE_HIP_COMPILER=/opt/rocm/llvm/bin/clang++ \
  -DCMAKE_HIP_COMPILER_ROCM_ROOT=/opt/rocm
cmake --build build-hip --parallel
ctest --test-dir build-hip --output-on-failure
```

[HIP C API](include/radeoncptc/hip.h) · [Layout and numerical contract](docs/hip.md)

### Run one layer without a model server

Use the HIP build above. The command accepts a CPTC4 matrix and one or more contiguous FP32 rows of 256 columns. It writes 2048 BF16 values per row. It performs dynamic symmetric A8 quantization per 128 inputs on the CPU and evaluates the projection on the GPU.

```bash
python3 - <<'PY'
from array import array
import random
random.seed(11)
for name, rows in [("w", 2048), ("x", 3)]:
    with open(name + ".f32", "xb") as f:
        array("f", (random.gauss(0, .02) for _ in range(rows * 256))).tofile(f)
PY
OMP_NUM_THREADS=8 build-hip/rcptc encode 2048 256 4 w.f32 layer.rcptc
build-hip/rcptc-linear layer.rcptc x.f32 y.bf16
```

For an existing **CPTC16Q5** Qwen4 checkpoint, extract a rank-local expert without requantizing. The stored expert is in the rotated basis. Pass `--fwht128` with its corresponding rank's unrotated activation slice. Each rank produces a partial sum. Protected BF16 experts and stock IQR weights are rejected.

```bash
python3 integrations/radiance/export_expert.py "$CPTC_MODEL" down.rcptc --layer 0 --expert 0 --rank 0
build-hip/rcptc-linear down.rcptc x.f32 rank0.bf16 --fwht128
python3 tests/linear.py build-hip down.rcptc  # requires NumPy
```

## Hosted Qwen4 inference

[Build, convert and serve Qwen4 on two R9700s](integrations/radiance/README.md). The adapter replaces 10,230 routed MoE Down weights. Radiance supplies the other model operations, TP2, MTP3, i4r KV and HTTP server. A separate full-model runtime remains on the roadmap.

[Reproduce the operator and paired service benchmarks](benchmarks/README.md). Use fixed-route microseconds for the Down projection and paired prompt results for model speed.

## Optional PyTorch integration

[Use the native layer on a ROCm PyTorch stream](docs/torch.md). The binding accepts device-side expert offsets, supports HIP graph replay and reuses the native file loader.
