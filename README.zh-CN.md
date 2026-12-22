# RadeonCPTC

[开发路线图](ROADMAP.md) · [下一步 · v0.2 完整原生 MoE](docs/plans/v0.2-native-moe.md) · [双卡实测报告](benchmarks/results/20261222/README.md) · [开发记录](CHANGELOG.md)

面向 AMD Radeon 的 CPTC 权重量化与原生 HIP 推理库。首个目标是 Radeon AI PRO R9700 上的 Qwen4-35B-A3B 路由专家 Down 投影。

- CPU 编解码器支持 2、3、4 bit。单张量格式和量化过程见 [格式说明](docs/format.md)。
- 独立 GPU 库支持 gfx1201、W4A8、BF16 输出和动态专家路由。当前每个专家的矩阵为 2048×256，与目标模型在 TP2 下的单卡分片一致。
- 整模服务通过 [Radiance 适配器](integrations/radiance/README.md) 运行。只替换 40 层中 10,230 个非保护路由专家的 Down 权重。注意力、TP2 通信、MTP3、i4r KV 与 HTTP 服务仍由 Radiance 负责。完整独立推理引擎是后续目标。

## 双卡实测

R9700 双卡，Qwen4-35B-A3B，TP2、batch 1、MTP3、i4r KV，关闭前缀缓存。每条请求自然结束，最多输出 256 token。表中的速度以官方 IQR-V4 为 100%，按相同提示词逐对计算，再取中位数。端到端速度按原版耗时除以候选耗时计算。

| 实际输入 | 配对数 | Prefill | Decode | 端到端速度 |
|---|---:|---:|---:|---:|
| 8K | 16 | 100.51% | 99.73% | 102.81% |
| 128K | 16 | 101.31% | 100.34% | 101.47% |
| 近 1M | 2 | 100.47% | 102.58% | 100.25% |

128K 下，候选服务的中位速度为 Prefill 15.28K tok/s、Decode 267.81 tok/s。8K 和 128K 的 Decode 区间都覆盖 100%，近 1M 只有两对。现有数据支持整模速度接近原版，稳定加速仍需更多测试。

在首张测试卡上，独立 HIP 库回放记录的专家路由，采用合成输入。1、4、257、2048 token 的 Down 算子分别达到原版 W4NL 的 1.085×、1.027×、1.270× 和 1.117×。改为均匀路由后，4 token 为 0.995×。详见[绝对速度、配对数据与不确定性](benchmarks/results/20261222/README.md)。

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
