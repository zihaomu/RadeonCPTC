# RadeonCPTC

[安装与快速开始](docs/runtime.md) · [本轮测试](benchmarks/results/20261222-runtime/README.md) · [开发路线图](ROADMAP.md) · [开发记录](CHANGELOG.md)

**1.0.0-dev 开发版**面向 AMD Radeon AI PRO R9700（gfx1201），可运行 Qwen4-35B-A3B 的单卡、双卡推理和 HTTP 服务。支持正式 IQR-V4 和校准后的 CPTC Down 整模。CPU [编解码器](docs/format.md)支持 2、3、4 bit，HIP 计算路径使用 CPTC4 权重和 A8 激活。

整模沿用 40 层中 10,230 个非保护路由专家的 CPTC4 Down。Gate/Up 保留 MAD，KV 默认 i4r。独立 [MoE 算子](docs/torch.md)另支持 CPTC4 Gate/Up。运行时将固定版本 Radiance 的 Apache-2.0 核心与 RadeonCPTC 内核静态链接，部署不需要上游程序、插件或源码。详见[来源与许可](THIRD_PARTY.md)。

## 快速开始

从源码构建和转换 BF16 请阅读[使用指南](docs/runtime.md)。已安装并持有相应权重时可直接运行以下命令。按本机映射指定可用设备。

```bash
export MODEL=/models/B-down-40.rad
HIP_VISIBLE_DEVICES=0 radeoncptc doctor --model "$MODEL"
radeoncptc inspect "$MODEL" --deep
HIP_VISIBLE_DEVICES=0 radeoncptc generate "$MODEL" '中国的首都是哪里？'
HIP_VISIBLE_DEVICES=0,1 radeoncptc serve "$MODEL" --tp 2 --context 131072 --port 8000
```

默认单卡 8K、并发 1、MTP0。测速配置加 `--tp 2 --mtp 3 --wire wht6 --kv i4r`，近 1M 另加 `--context 1048576`。切换 MTP 深度可能改变贪心输出。

## 双卡首轮测试

两张 R9700，TP2、batch 1、WHT6、MTP3、i4r，分块 2K，关闭前缀缓存。每题最多生成 256 个 token，自然停止。速度列是候选各项中位数，最后一列是与官方 IQR-V4 配对后逐项取速度比中位数。长窗两对结果只用于确认可运行。

| 实际输入 | 配对数 | Prefill | Decode | 首 token | 端到端 | 相对速度（Prefill / Decode / 端到端） |
|---|---:|---:|---:|---:|---:|---:|
| 8K | 16 | 16.89K tok/s | 281.22 tok/s | 0.49 秒 | 1.03 秒 | 99.38% / 100.55% / 103.28% |
| 128K | 16 | 15.30K tok/s | 267.35 tok/s | 8.61 秒 | 9.25 秒 | 100.94% / 100.14% / 101.45% |
| 近 1M | 2 | 9.77K tok/s | 93.44 tok/s | 107.53 秒 | 109.94 秒 | 97.28% / 102.75% / 97.11% |

**尚未达到正式版验收线。** 部分指标低于 100%。权重质量对照中平均 KL 下降，但 Top-1 与 GSM8K 的置信区间仍越过预设下限。首轮测速、缓存实验、实现版本和复测约束见[内置引擎报告](benchmarks/results/20261222-runtime/README.md)。原先的[托管报告](benchmarks/results/20261222/README.md)单独保留。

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
