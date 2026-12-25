# RadeonCPTC

[中文快速开始](README.zh-CN.md) · [Direct service (中文)](docs/native-engine/service.md) · [Integrated runtime](docs/runtime.md) · [Benchmarks](benchmarks/results/20261223-tp1/README.md) · [Runtime proposal (中文)](docs/native-runtime.md) · [Native engine plan (中文)](docs/native-engine/README.md) · [Roadmap](ROADMAP.md) · [Milestones](CHANGELOG.md)

**1.0.0-dev** runs Qwen4-35B-A3B on one or two Radeon AI PRO R9700s (gfx1201). The independent Direct service uses Rust, C++ and HIP. The separate integrated package links the pinned Apache-2.0 Radiance core with native CPTC4 kernels. Both need system ROCm and model files at runtime. See [provenance](THIRD_PARTY.md).

## Direct native engine

**[Build and serve Direct](docs/native-engine/service.md)** · [Architecture](docs/native-engine/rust-control-plane.md) · [Service qualification](benchmarks/results/20261224-service/README.md)

The independent Rust and Tokio service runs Qwen4 through a C ABI, C++ Direct and HIP. It provides streaming chat, continuous batching, cancellation, immutable session snapshots and shared agent branches. The service uses a text-only OpenAI-compatible subset and greedy decoding. Set `MODEL` to a local CPTC4 Down RAD file and `TOKENIZER` to its matching tokenizer.json.

[Direct with independent trunk and MoE blocks](benchmarks/results/20261225-direct-registry/README.md) · On one R9700, 512-row trunk slices and 4K routed blocks reached **2.79K prefill and 56.17 decode tok/s at 128K**, and **1.94K prefill and 58.47 decode tok/s near 1M**. Single CLI requests at batch 1, 128 generated tokens each. All output IDs matched the previous runs. The code task was incomplete at this budget. Defaults are unchanged.

[Direct on one R9700](benchmarks/results/20261225-calibrate/README.md) · Qwen4-35B-A3B reached **1.19K prefill and 47.83 decode tok/s** on a near-1M prompt with scratch reuse and parallel QSA selection. The 128 output IDs matched the reference. On 12 separate mixed prompts, a distilled DFlash2 selector raised tokens per target call from 2.741 to 2.835 at fixed draft budget. [Experiment settings](docs/native-engine/calibration.md).

[Direct long-context and verification results](benchmarks/results/20261225-horizon/README.md) · On two R9700s, a near-1M input with 128 generated tokens reached 1.71K prefill and 90.48 decode tok/s in the native CLI. The 128 output IDs matched TP1. This is a single retrieval and code prompt with truncated output. [Reproduce the test](docs/native-engine/verification-horizon.md).

[TP2 verification and DFlash2 prefix selection](benchmarks/results/20261225-verify/README.md) · On two R9700s the [opt-in Direct CLI settings](docs/native-engine/verification-prefix.md) reached **142.82 tok/s** versus **126.78 tok/s** with the prior adaptive policy in the same build. At batch 1, committed tokens per target call rose from 2.79 to 3.29. Each configuration used two starts, three repeated prompts (128 to 8K input tokens) and 96 output tokens per request. These are offline results. Defaults are unchanged.

[TP2 expert returns and kernel fusion](benchmarks/results/20261225-fusion/README.md) · On two R9700s, the [opt-in Direct configuration](docs/native-engine/native-fusion.md) cut mean cross-GPU payload **46.76%**, from 31.26 to 16.64 GB per run including prefill and warmup. Batch 1 DFlash2 decode measured **130.64 tok/s** versus **128.76 tok/s** for the control across two starts per configuration with 128 to 8K inputs. The 1.46% difference is too small to establish a sustained decode gain.

[Verification and expert routing](benchmarks/results/20261224-windows/README.md) · With [experimental options](docs/native-engine/verification-windows.md), Direct CLI with DFlash2 decoded **62.16 tok/s on one R9700** and **128.54 tok/s on two** (pooled across two starts). These rates cover seven warm requests per start at batch 1, with 128 to 8K input tokens and 96 generated tokens each. Defaults are unchanged.

[GDN and TP2 update](benchmarks/results/20261224-gdn/README.md) · On one R9700, the median paired decode gain was **3.0%** across 14 warm requests with speculation off. At 8K, decode rose from 44.44 to 45.87 tok/s. Segmented TP2 graphs are experimental and disabled by default.

[Eight native optimizations and measurements](docs/native-engine/direct-optimization.md) covers two-card head sharding, graph transfers, HC fusion, tiled QSA, MoE verification, INT8 drift, PLE residency and optional seven-token DFlash2.

[Direct kernel experiments](docs/native-engine/kernel-registry.md) documents the opt-in GU, trunk, WMMA, HC, QSA, DFlash2 and draft-head paths, their controls and the adaptive registry. See the [R9700 measurements](benchmarks/results/20261225-direct-registry/README.md).

### Direct on two R9700s before the GDN update

Qwen4-35B-A3B, TP2, one slot, MTP3, CPTC4 Down, MAD Gate/Up and i4r KV. These are single observations from the Rust ID interface. The 8K row uses the repeated coding request.

| Input | Prefill | Decode | First token | Engine time |
|---|---:|---:|---:|---:|
| 8K | 3.25K tok/s | 94.28 tok/s | 2.52 s | 3.88 s |
| 128K | 2.78K tok/s | 100.43 tok/s | 47.16 s | 49.06 s |

[Streaming and paired measurements](benchmarks/results/20261224-decode/README.md) include separate HTTP chats with the standard template. At 8K, visible content arrived at 2.54 s and the request finished at 5.21 s. At 128K the times were 47.22 s and 49.76 s. Both reached the 192-token limit and matched the greedy CLI text and stop reason. Long-input rates depend on load and draft acceptance.

For a separate 8K CLI workload with a fixed 96-token output, median warm decode was **44.57 tok/s on TP1**, **54.65 on TP2** and **88.88 on TP2 with MTP3**. The first two runs used greedy decoding without speculation.

In a previous single-card R9700 streaming test with greedy decoding and no speculation, time to first visible content was 5.36 s at 8K and 96.91 s at 128K. Both responses reached the 192-token cap and matched the CLI text. A separate 128K session resumed from NVMe and returned eight more tokens in 0.95 s after model startup. [Test configuration and limits](benchmarks/results/20261224-service/README.md)

```bash
# Linux, ROCm + rocBLAS, CMake, Ninja, C/C++17, Rust 1.90 and Cargo.
bash runtime/build-direct.sh out/direct-build out/direct-01
HIP_VISIBLE_DEVICES=0 out/direct-01/bin/rcptc-service --model "$MODEL" --tokenizer "$TOKENIZER" \
  --listen 127.0.0.1:8140 --context 16384 --slots 4 --graph --bf16-index
```

```bash
# Start separately with the HIP ordinals of two idle cards.
HIP_VISIBLE_DEVICES=0,1 out/direct-01/bin/rcptc-service --model "$MODEL" --tokenizer "$TOKENIZER" \
  --listen 127.0.0.1:8140 --context 133120 --slots 1 --tp 2 --mtp 3 --bf16-index --chunk 512 --max-new 192
```

### Earlier Direct CLI baseline

[Quick start (中文)](docs/native-engine/direct.md) · [Architecture diagram (中文)](docs/native-engine/direct.md#数据流和资源归属) · [Measurements and reproduction](benchmarks/results/20261224-direct-parallel/README.md) · [Progress](docs/native-engine/progress.md)

Direct runs Qwen4 in C++, HIP and rocBLAS without PyTorch, ATen or the integrated service. The table below preserves the earlier CLI measurements before the HC and QSA changes. The runs used Qwen4-35B-A3B, CPTC4 Down, MAD Gate/Up, i4r KV, R9700, batch 1. TP1 uses full-step graphs. TP2 shards the routed experts and output vocabulary, with resident INT8 expert operands.

| Input | Mode | Prefill | Decode | First token | End to end |
|---|---|---:|---:|---:|---:|
| 8K | TP1 | 1.55K tok/s | 42.13 tok/s | 5.30 s | 8.34 s |
| 8K | TP1 + MTP1 | 1.50K tok/s | 48.02 tok/s | 5.47 s | 8.14 s |
| 8K | TP2 | 2.49K tok/s | 43.99 tok/s | 3.29 s | 6.20 s |
| 8K | TP2 + MTP1 | 2.41K tok/s | 84.34 tok/s | 3.40 s | 4.92 s |
| 8K | TP2 + MTP3 | 2.32K tok/s | 92.02 tok/s | 3.53 s | 4.92 s |
| 128K | TP1 | 1.36K tok/s | 39.79 tok/s | 96.33 s | 101.13 s |
| 128K | TP1 + MTP1 | 1.33K tok/s | 51.81 tok/s | 98.45 s | 102.13 s |
| 128K | TP2 | 1.98K tok/s | 48.50 tok/s | 66.06 s | 70.00 s |
| 128K | TP2 + MTP1 | 1.98K tok/s | 80.66 tok/s | 66.06 s | 68.43 s |
| 128K | TP2 + MTP3 | 1.97K tok/s | 85.94 tok/s | 66.52 s | 68.74 s |

Each row is one request. The repeated 8K coding prompt ended at EOS after 129 tokens. At 128K the model produced the requested function and hit the 192-token limit during the explanation. IDs and stop reasons matched across configurations. See [the original ATen comparison](benchmarks/results/20261224-direct/README.md) for differences between backends. The integrated service results below use a separate workload.

## Integrated runtime performance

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

## Integrated runtime quick start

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
