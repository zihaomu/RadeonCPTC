# RadeonCPTC

[安装与快速开始](docs/runtime.md) · [测试详情](benchmarks/results/20261223-tp1/README.md) · [独立引擎设计](docs/native-runtime.md) · [八阶段实施计划](docs/native-engine/README.md) · [开发路线图](ROADMAP.md) · [开发记录](CHANGELOG.md)

**1.0.0-dev 开发版**面向 AMD Radeon AI PRO R9700（gfx1201），可运行 Qwen4-35B-A3B 的单卡、双卡推理和 HTTP 服务。支持正式 IQR-V4 和校准后的 CPTC Down 整模。CPU [编解码器](docs/format.md)支持 2、3、4 bit，HIP 计算路径使用 CPTC4 权重和 A8 激活。

**[RadeonCPTC Direct 快速开始](docs/native-engine/direct.md)**　C++、HIP 和 rocBLAS 直接执行 Qwen4 全部 40 层，使用分页 i4r 和整步贪心解码图，无需 PyTorch 或 ATen。单张 R9700 上，[同一 128 token 短输入实测](benchmarks/results/20261224-direct/README.md)中 Direct 为 **43.96 tok/s**，旧 ATen 原型为 **16.20 tok/s**。目前限 TP1，部分输出与旧版有分歧。下方 MTP3 性能表属于集成版。

**独立引擎原型** · [P0–P2 最新进展](docs/native-engine/progress.md) · [构建和运行](docs/native-engine/run.md) · [八阶段实测报告](benchmarks/results/20261223-native-engine/README.md)。[原生 C++ 复测](benchmarks/results/20261223-native-focus/README.md)中，双卡短输入 Decode 由 12.49 提高到 16.02 tok/s。保持原始 128K 输入和 192 步预算，实验选项 `--bf16-index` 让模型给出了加法函数。该结果限本题。下表为集成开发版的性能。

## Qwen4-35B-A3B 推理速度

**TP1** 使用单张 Radeon AI PRO R9700（32 GiB），**TP2** 使用两张。两组均采用 Batch 1、MTP3、i4r KV 和同一份 CPTC4 Down、MAD Gate/Up 权重。双卡通信使用 WHT6。

| 上下文 | 配置 | Prefill | Decode | 首 token | 端到端 |
|---|---|---:|---:|---:|---:|
| 8K | TP1 | 9.75K tok/s | 227.01 tok/s | 0.84 秒 | 1.48 秒 |
| 8K | TP2 | 16.85K tok/s | 281.51 tok/s | 0.49 秒 | 0.95 秒 |
| 128K | TP1 | 8.95K tok/s | 212.67 tok/s | 14.68 秒 | 15.57 秒 |
| 128K | TP2 | 15.29K tok/s | 268.74 tok/s | 8.61 秒 | 9.17 秒 |
| 近 1M | TP1 | 6.86K tok/s | 85.58 tok/s | 153.05 秒 | 155.36 秒 |
| 近 1M | TP2 | 10.07K tok/s | 94.33 tok/s | 104.26 秒 | 106.84 秒 |

表中各项均为中位数。8K、128K 各测 16 条请求，近 1M 测 4 条，均关闭前缀复用。近 1M 实际输入 1,048,256 个 token，单卡有 1 条、双卡有 3 条回答达到 256 token 输出上限。[测试详情](benchmarks/results/20261223-tp1/README.md) · [精度验证](benchmarks/results/20261222-full/quality.md)

## 快速开始

从源码构建和转换 BF16 请阅读[使用指南](docs/runtime.md)。已安装并持有相应权重时可直接运行以下命令。按本机映射指定可用设备。

```bash
export MODEL=/models/qwen4-35b-a3b-cptc4-down.rad
HIP_VISIBLE_DEVICES=0 radeoncptc doctor --model "$MODEL"
radeoncptc inspect "$MODEL" --deep
HIP_VISIBLE_DEVICES=0 radeoncptc generate "$MODEL" '中国的首都是哪里？'
HIP_VISIBLE_DEVICES=0,1 radeoncptc serve "$MODEL" --tp 2 --context 131072 --port 8000
```

默认单卡 8K、并发 1、MTP0。复现上表时使用 `--mtp 3 --kv i4r --context 1048576`，单卡指定 `--tp 1`，双卡指定 `--tp 2 --wire wht6`。切换 MTP 深度可能改变贪心输出。

整模沿用 40 层中 10,230 个非保护路由专家的 CPTC4 Down。Gate/Up 保留 MAD，KV 默认 i4r。独立 [MoE 算子](docs/torch.md)另支持 CPTC4 Gate/Up。运行时将固定版本 Radiance 的 Apache-2.0 核心与 RadeonCPTC 内核静态链接，部署不需要上游程序、插件或源码。详见[来源与许可](THIRD_PARTY.md)。

## 在 Radeon 上运行一个投影

准备 Linux、CMake、C++17、Python 3 和支持 gfx1201 的 ROCm。先在项目根目录编译，运行测试，再用随机输入验证单层推理。命令需要一个空的输出目录或未使用过的样例文件名。

```bash
cmake -S . -B build-hip -DCMAKE_BUILD_TYPE=Release -DRCPTC_HIP=ON \
  -DCMAKE_HIP_COMPILER=/opt/rocm/llvm/bin/clang++ \
  -DCMAKE_HIP_COMPILER_ROCM_ROOT=/opt/rocm
cmake --build build-hip --parallel
ctest --test-dir build-hip --output-on-failure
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

输出是 3×2048 的 BF16 矩阵。CPU 编码器用于格式验证。复现整模量化还需要 BF16 原始模型和匹配的 RADGRAM2 校准数据。仓库不分发模型权重。

[HIP 接口](docs/hip.md) · [ROCm PyTorch 接入](docs/torch.md) · [整模构建与服务配置](integrations/radiance/README.md) · [测试方法](benchmarks/README.md) · [里程碑](CHANGELOG.md)
