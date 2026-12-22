# RadeonCPTC

Native low-bit weight compression and inference for AMD Radeon. The first target is RDNA4 wave32 on the Radeon AI PRO R9700. The first workload is the routed MoE Down projection of Qwen4-35B-A3B.

The standalone library owns its bitstream, CPU reference and HIP implementation. A separate integration uses Radiance as a host for end-to-end tests. The comparison target is stock IQR-V4 on the same GPU pair.

[Design and performance contract](docs/design.md) · [Milestone log](CHANGELOG.md)

Research background includes [Computed Permutation Trellis Coding](https://arxiv.org/abs/2611.22019), [QTIP](https://arxiv.org/abs/2406.11235) and [SealKV](https://github.com/Dao-AILab/sealkv-kv-quant-inference).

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
