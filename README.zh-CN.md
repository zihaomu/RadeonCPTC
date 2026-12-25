# RadeonCPTC

[独立服务](docs/native-engine/service.md) · [集成版快速开始](docs/runtime.md) · [测试详情](benchmarks/results/20261223-tp1/README.md) · [独立引擎设计](docs/native-runtime.md) · [八阶段实施计划](docs/native-engine/README.md) · [开发路线图](ROADMAP.md) · [开发记录](CHANGELOG.md)

**1.0.0-dev 开发版**面向 AMD Radeon AI PRO R9700（gfx1201），可运行 Qwen4-35B-A3B 的单卡、双卡推理和 HTTP 服务。支持正式 IQR-V4 和校准后的 CPTC Down 整模。CPU [编解码器](docs/format.md)支持 2、3、4 bit，HIP 计算路径使用 CPTC4 权重和 A8 激活。

## Direct 原生引擎

**[安装与启动 Rust 服务](docs/native-engine/service.md)** · [架构与里程碑](docs/native-engine/rust-control-plane.md) · [服务实测](benchmarks/results/20261224-service/README.md)

Rust + Tokio 负责请求调度、会话和存储策略，通过批次级 C ABI 驱动 C++ Direct 与 HIP。独立服务支持文本流式生成、连续批处理、取消、跨进程恢复和 Agent 分支。使用匹配的 CPTC4 Down 权重与分词器，按实际部署设置 `MODEL` 和 `TOKENIZER`。

[Direct 单卡长窗和草稿蒸馏](benchmarks/results/20261225-calibrate/README.md) · 单张 R9700 运行 Qwen4-35B-A3B，复用显存并启用并行 QSA 筛选，近 1M 输入达到 **1.19K Prefill、47.83 Decode tok/s**，128 枚输出与参考一致。另测 12 道混合题，在固定草稿预算下，蒸馏使每次目标调用提交量从 2.741 增至 2.835 枚。[实验配置](docs/native-engine/calibration.md)。

[Direct 长窗口与八行验证实测](benchmarks/results/20261225-horizon/README.md) · 双 R9700、TP2、Batch 1，原生 CLI 近 1M 输入达到 1.71K Prefill、90.48 Decode tok/s。128 枚输出与 TP1 一致。本次仅测一道检索加代码题，代码在输出上限处截断。[复现方法](docs/native-engine/verification-horizon.md)。

[双卡验证与 DFlash2 草稿前缀实测](benchmarks/results/20261225-verify/README.md) · 双 R9700、Batch 1 的 [Direct CLI 实验配置](docs/native-engine/verification-prefix.md)将 Decode 从同版本自适应对照的 **126.78** 提至 **142.82 tok/s**。每次目标调用平均提交 2.79 → 3.29 枚。每组独立启动两次，重复使用三条 128 至 8K 的提示，每条生成 96 枚。这是离线结果，默认配置不变。

[双卡专家回传和内核融合实测](benchmarks/results/20261225-fusion/README.md) · 双 R9700 使用 [Direct 实验配置](docs/native-engine/native-fusion.md)，每次启动的平均跨卡载荷从 31.26 GB 降至 16.64 GB，减少 **46.76%**，含预热和 Prefill。Batch 1，DFlash2，输入 128 到 8K，每组独立启动两次。Decode 从 **128.76** 变为 **130.64 tok/s**，1.46% 的差距尚不足以确认稳定提速。

[验证内核与专家分卡实测](benchmarks/results/20261224-windows/README.md) · 在 R9700 上启用[实验开关](docs/native-engine/verification-windows.md)，Direct CLI 的 DFlash2 混合输入 Decode 为单卡 **62.16**、双卡 **128.54 tok/s**（两次启动合计）。Batch 1，每次启动 7 条热请求，128 到 8K 输入，每条生成 96 枚。默认配置保持不变。

[GDN 与 TP2 进展](benchmarks/results/20261224-gdn/README.md) · 单张 R9700 关闭推测解码，14 对热请求的 Decode 配对中位数提升 **3.0%**。8K 从 44.44 提升到 45.87 tok/s。双卡分段图为实验选项，默认关闭。

[八项原生优化与实测](docs/native-engine/direct-optimization.md) · 单卡专家验证、分块 QSA、双卡 GDN 和 QSA 分头、INT8 精度对照、PLE 驻留、图内传输与 DFlash2 启动方法。

### GDN 更新前的双卡 Direct 实测

Qwen4-35B-A3B，双 R9700，TP2，单槽，MTP3，CPTC4 Down，MAD Gate/Up，i4r KV。下表使用 Rust 服务的 ID 入口。每行一次代码题，8K 取重复请求，128K 取近满窗请求。

| 输入 | Prefill | Decode | 首 token | 引擎总耗时 |
|---|---:|---:|---:|---:|
| 8K | 3.25K tok/s | 94.28 tok/s | 2.52 s | 3.88 s |
| 128K | 2.78K tok/s | 100.43 tok/s | 47.16 s | 49.06 s |

[真实 HTTP 流式测试和配对复测](benchmarks/results/20261224-decode/README.md)另用标准聊天模板。8K 首段可见文本 2.54 秒，5.21 秒完成。128K 首段 47.22 秒，49.76 秒完成。两次均在 192 token 处截断，可见文本和停止原因与关闭推测的 CLI 一致。单次长输入结果受负载与草稿接受率影响。

另用同一条 8K 代码请求、固定 96 个输出 token 做 CLI 热跑，Decode 中位数分别为 **TP1 44.57**、**TP2 54.65** 和 **TP2 + MTP3 88.88 tok/s**。其中 TP1、TP2 关闭推测。

[上一版单卡实测](benchmarks/results/20261224-service/README.md)使用贪心、关闭推测，8K 和 128K 的首段可见文本分别在 5.36 秒和 96.91 秒到达。各测一次，均达到 192 token 上限，文本与 CLI 一致。另一次会话测试中，模型已就绪时从 NVMe 恢复 128K 状态并续写 8 枚 token 用时 0.95 秒。[测量条件与限制](benchmarks/results/20261224-service/README.md)

```bash
# 需要 Linux、ROCm、rocBLAS、CMake、Ninja、C/C++17、Rust 1.90 和 Cargo。
bash runtime/build-direct.sh out/direct-build out/direct-01
HIP_VISIBLE_DEVICES=0 out/direct-01/bin/rcptc-service --model "$MODEL" --tokenizer "$TOKENIZER" \
  --listen 127.0.0.1:8140 --context 16384 --slots 4 --graph --bf16-index
```

```bash
# 单独启动双卡单槽服务，先将可见设备改为两张空闲卡的 HIP 序号。
HIP_VISIBLE_DEVICES=0,1 out/direct-01/bin/rcptc-service --model "$MODEL" --tokenizer "$TOKENIZER" \
  --listen 127.0.0.1:8140 --context 133120 --slots 1 --tp 2 --mtp 3 --bf16-index --chunk 512 --max-new 192
```

### 早期 Direct CLI 基线

[快速开始](docs/native-engine/direct.md) · [双卡架构图](docs/native-engine/direct.md#数据流和资源归属) · [实测与复测](benchmarks/results/20261224-direct-parallel/README.md) · [进度表](docs/native-engine/progress.md)

Direct 使用 C++、HIP 和 rocBLAS，执行时无需 PyTorch、ATen 或集成服务。下表保留优化前的 CLI 数据，使用 Qwen4-35B-A3B、CPTC4 Down、MAD Gate/Up、i4r KV、R9700、Batch 1。TP1 使用整步图，TP2 切分路由专家和词表投影，常驻展开后的 INT8 专家权重。

| 输入 | 配置 | Prefill | Decode | 首 token | 端到端 |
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

每行一次请求，8K 取第二次代码题，输出 129 个 token 后遇到 EOS。128K 输出了所需函数，解释在 192 token 上限处截断。各配置输出 ID 和停止原因一致。首版与 ATen 的输出差异见[历史对照](benchmarks/results/20261224-direct/README.md)。下方集成版采用独立的服务测试。

## 集成版 Qwen4-35B-A3B 推理速度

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

## 集成版快速开始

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
