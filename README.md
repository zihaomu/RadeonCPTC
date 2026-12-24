# RadeonCPTC

[中文快速开始](README.zh-CN.md) · [Install and serve](docs/runtime.md) · [Benchmarks](benchmarks/results/20261223-tp1/README.md) · [Runtime proposal (中文)](docs/native-runtime.md) · [Native engine plan (中文)](docs/native-engine/README.md) · [Roadmap](ROADMAP.md) · [Milestones](CHANGELOG.md)

**1.0.0-dev** runs Qwen4-35B-A3B on one or two Radeon AI PRO R9700s (gfx1201). The package links the pinned Apache-2.0 Radiance core with native CPTC4 kernels, built-in model and quantization support, and an HTTP service. It needs the system ROCm stack and model files at runtime. See [provenance](THIRD_PARTY.md).

**[RadeonCPTC Direct](docs/native-engine/direct.md)** runs all 40 Qwen4 layers in a standalone C++/HIP process with rocBLAS, paged i4r KV and a greedy decode graph. On one R9700, the [matched 128-token test](benchmarks/results/20261224-direct/README.md) measured **43.96 tok/s** with Direct and **16.20 tok/s** with the ATen prototype. Direct is experimental, TP1 only. Some greedy outputs differ. The integrated MTP3 numbers below are separate.

**Independent engine prototype** · [P0–P2 progress tracker (中文)](docs/native-engine/progress.md) · [Build and run](docs/native-engine/run.md) · [Eight-phase hardware report](benchmarks/results/20261223-native-engine/README.md). [Native C++ measurements](benchmarks/results/20261223-native-focus/README.md) show TP2 decode rising from 12.49 to 16.02 tok/s on a short prompt with HIP Graphs and coalesced transfers. With the original 128K coding prompt and a 192-token budget, experimental BF16 rounding of QSA index operands yielded the requested function. This is a single task result. The table below measures the integrated package.

## Qwen4-35B-A3B performance

**TP1** uses one Radeon AI PRO R9700 (32 GiB). **TP2** uses two. Both runs used batch 1, MTP3, i4r KV and the same checkpoint with CPTC4 Down and MAD Gate/Up. TP2 used WHT6.

| Context | GPUs | Prefill | Decode | TTFT | End-to-end |
|---|---|---:|---:|---:|---:|
| 8K | TP1 | 9.75K tok/s | 227.01 tok/s | 0.84 s | 1.48 s |
| 8K | TP2 | 16.85K tok/s | 281.51 tok/s | 0.49 s | 0.95 s |
| 128K | TP1 | 8.95K tok/s | 212.67 tok/s | 14.68 s | 15.57 s |
| 128K | TP2 | 15.29K tok/s | 268.74 tok/s | 8.61 s | 9.17 s |
| Near 1M | TP1 | 6.86K tok/s | 85.58 tok/s | 153.05 s | 155.36 s |
| Near 1M | TP2 | 10.07K tok/s | 94.33 tok/s | 104.26 s | 106.84 s |

Each configuration ran 16 requests at 8K, 16 at 128K and 4 at 1,048,256 input tokens. The table shows medians with prefix reuse disabled. In the longest group, 1 of 4 TP1 responses and 3 of 4 TP2 responses reached the 256-token output cap. [Measurement details](benchmarks/results/20261223-tp1/README.md) · [Quality checks](benchmarks/results/20261222-full/quality.md)

## Quick start

The runtime defaults to i4r KV and MTP0. To reproduce the benchmark settings, use `--mtp 3 --kv i4r --context 1048576` with `--tp 1` on one card or `--tp 2 --wire wht6` on two. Changing MTP depth can change greedy outputs.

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

The model uses CPTC4 for 10,230 routed Down projections. The standalone [MoE library](docs/torch.md) also supports CPTC4 Gate/Up.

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

For an existing **CPTC16Q5** Qwen4 checkpoint, extract a rank-local expert without requantizing. The stored expert is in the rotated basis. Pass `--fwht128` with its corresponding rank's unrotated activation slice. Each rank produces a partial sum. Protected BF16 experts and IQR weights are rejected.

```bash
python3 integrations/radiance/export_expert.py "$CPTC_MODEL" down.rcptc --layer 0 --expert 0 --rank 0
build-hip/rcptc-linear down.rcptc x.f32 rank0.bf16 --fwht128
python3 tests/linear.py build-hip down.rcptc  # requires NumPy
```

## Hosted Qwen4 inference

[Build, convert and serve Qwen4 on two R9700s](integrations/radiance/README.md). The adapter replaces 10,230 routed MoE Down weights. Radiance supplies the other model operations, TP2, MTP3, i4r KV and HTTP server.

[Reproduce the operator and paired service benchmarks](benchmarks/README.md). Use fixed-route timings for individual projections and request timings for end-to-end inference.

## Optional PyTorch integration

[Use the native layer on a ROCm PyTorch stream](docs/torch.md). The binding accepts device-side expert offsets, supports HIP graph replay and reuses the native file loader.

## Research background

[Computed Permutation Trellis Coding](https://arxiv.org/abs/2611.22019), [QTIP](https://arxiv.org/abs/2406.11235) and [SealKV](https://github.com/Dao-AILab/sealkv-kv-quant-inference).
