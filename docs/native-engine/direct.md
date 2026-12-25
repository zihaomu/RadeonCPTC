# RadeonCPTC Direct · Qwen4 的 C++ / HIP 执行器

[架构图](#数据流和资源归属) · [TP1、TP2 和 MTP 实测](../../benchmarks/results/20261224-direct-parallel/README.md) · [首版与 ATen 的差异](../../benchmarks/results/20261224-direct/README.md) · [进度表](progress.md) · [历史 ATen 对照](run.md)

本文描述现有 CLI。[Rust + Tokio 服务](service.md)通过 [C ABI](../../include/radeoncptc/direct.h)调用同一个 Direct 执行器。当前构建无需 Rust。

`rcptc-direct` 从 RAD 文件读取 Qwen4-35B-A3B，完成整段 Prefill、增量 Decode 和贪心采样。编译和运行 ID 接口都只需 C++、HIP、rocBLAS 和本仓库内核。默认单卡，单流。旧 ATen 实验程序是单独的目标，Direct 没有回退到它的代码。现有集成版服务保持不变。

## 构建与启动

验证环境为 Linux、Radeon AI PRO R9700 32 GiB、gfx1201 和 ROCm 10.1。使用带 HIP 编译器及 rocBLAS 开发包的环境，准备 CMake 3.22 以上、Ninja 和 C++17 编译器。在仓库根目录执行以下命令。

```bash
export ROCM_PATH="${ROCM_PATH:-/opt/rocm}"
cmake -S . -B build-direct -G Ninja \
  -DCMAKE_BUILD_TYPE=Release -DCMAKE_PREFIX_PATH="$ROCM_PATH" \
  -DCMAKE_HIP_COMPILER="$ROCM_PATH/llvm/bin/clang++" \
  -DCMAKE_HIP_COMPILER_ROCM_ROOT="$ROCM_PATH" \
  -DRCPTC_HIP=ON -DRCPTC_DIRECT=ON -DRCPTC_NATIVE_ATEN=OFF \
  -DBUILD_TESTING=OFF
cmake --build build-direct --target rcptc-direct --parallel 6
build-direct/rcptc-direct --help
ldd build-direct/rcptc-direct
```

选择一张空闲卡并在当前进程中将它映射为逻辑设备 0。设置 `MODEL` 为 [CPTC4 Down、MAD Gate/Up 实验权重](../../benchmarks/results/20261222-full/README.md)，`TOKENIZER` 为与之配套的 Qwen4 tokenizer.json。普通 IQR-V4 RAD 及其他量化配方不适用于这条路径。请勿将扩展名相同视作兼容。示例文件名供替换。

```bash
export MODEL=/models/qwen4-35b-a3b-cptc4-down.rad
export TOKENIZER=/models/qwen4/tokenizer.json
export EXE="$PWD/build-direct/rcptc-direct"
"$EXE" "$MODEL" --graph --bf16-index --max-new 32 < prompts.ids
```

每行是一个已套用聊天模板的十进制 token ID 序列，空格分隔。每个请求按输入顺序返回一行 JSON。`ids` 为新增 ID，含实际采到的终止符。只允许 ID 0 到 248319。遇到非法输入、错误权重或资源不足会以非零状态退出。默认一个槽位，可常驻并逐行收发。

### 可选文本接口

若手上只有文本，安装 Python 包 `tokenizers` 即可使用下方适配器。验证时使用 0.23.3。分词、套模板和解码均在独立进程中进行。省略最后一项时从标准输入逐行读取，每行独立，整场只加载一次模型。

```bash
PYTHONPATH=python python3 -m rcptc_native.direct \
  "$EXE" "$MODEL" "$TOKENIZER" --graph --bf16-index --max-new 192 \
  '法国的首都是哪里？只输出城市名称。'
```

### 双卡与推测解码

使用两张空闲的 R9700，确认同一进程能看见两张卡并支持双向 HIP P2P。第 0 张卡管理主干、请求和缓存，第 1 张持有自己的专家分片和词表分片。以下命令分别运行 TP1 原生图、TP2 贪心、TP2 加一个 MTP 草稿。它们均使用 512 token 一块的原生 Prefill。

```bash
"$EXE" "$MODEL" --tp 1 --graph --bf16-index --chunk 512 --max-new 192 < prompts.ids
"$EXE" "$MODEL" --tp 2 --bf16-index --chunk 512 --max-new 192 < prompts.ids
"$EXE" "$MODEL" --tp 2 --bf16-index --chunk 512 --max-new 192 --mtp 1 < prompts.ids
```

双卡实验路径可以在上述双卡命令中加 `--graph`。保留同一份输入，再跑一次关闭图的对照。检查 `capture_us`、`replays`、`peer_projections`、`peer_bytes` 和输出 ID。[双卡复测工具](../../benchmarks/direct_tp2.py)另外核对每层包长。首次捕获成本和热重放应分开统计。

使用文本接口试跑双卡推测解码时，可以直接执行下面的命令。先设置好上文的三个环境变量。

```bash
PYTHONPATH=python python3 -m rcptc_native.direct \
  "$EXE" "$MODEL" "$TOKENIZER" --tp 2 --mtp 1 --chunk 512 --bf16-index \
  '写一个 Python 函数，返回两个整数之和。'
```

`--mtp 1` 是一个起点。需要对特殊请求测量实际接受率后再决定是否增加到 2 或 3。短答案可能在第一轮就遇到 EOS。每轮会为全部草稿支付计算成本，增加深度可能降低吞吐。回复中 `rounds` 表示实际验证轮数，`proposed` 和 `accepted` 分别统计提出和接受的草稿数。匹配的 EOS 算作接受，修正 token 和额外采样 token 不计入接受数。关闭 MTP 时三个计数均为零。

### 参数与边界

| 选项 | ID 程序默认值 | 作用 |
|---|---:|---|
| `--context` | 8192 | 全部请求共享的上下文页预算，向上取整成 256 token 一页。每个请求另受原始长度限制。最大参数值 1048576。见[长窗口、精度校验和显存复用](verification-horizon.md)。 |
| `--chunk` | 256 | 每轮最多处理的输入行数，1 至 1024。分块会影响归约形状。 |
| `--max-new` | 32 | 每个请求的生成上限，文本适配器默认 192。须满足 输入长度 + 上限 − 1 ≤ context。 |
| `--slots` | 1 | 1 至 16 个固定递归状态槽。多槽适合已备好的离线输入文件，读取下一行时可能阻塞。 |
| `--tp` | 1 | 1 或 2。TP2 默认使用双流和事件，可选实验性分段图。 |
| `--mtp` | 0 | 每轮 0 至 3 个草稿。非零时需要模型内置的预测层、一个请求槽，且 chunk 大于草稿数。 |
| `--packed-prefill` | 关 | TP1 保持打包专家路径，省去 512 MiB 临时区。TP2 使用常驻分片，不能与该项组合。 |
| `--graph` | 关 | 单请求 Decode 用新位置、ID 和页表重放。TP1 为整步图，TP2 为分段图。首次捕获计入耗时。 |
| `--bf16-index` | 关 | QSA 索引计算使用 BF16 舍入，KV 仍为 i4r。实测报告显式打开。 |

128K 输入配 192 个输出时可用 `--context 133120 --chunk 512 --max-new 192`。输入恰好填满窗口时仅能返回最后一次 Prefill 已算出的首个 token。

## 数据流和资源归属

![RadeonCPTC Direct 双卡架构图，展示主机调度、两张 R9700 的计算分工和 MTP 状态提交](direct-architecture.png)

[查看高清 PNG](direct-architecture.png) · [可编辑 SVG](direct-architecture.svg)

图中展示的是早期双卡执行路径。图中的“后半 logits”箭头已在 [6bc531e 版](../../benchmarks/results/20261224-decode/README.md)改为每个位置回传 8 字节候选。主机负责调度与提交，GPU 0 持有主干状态。两张卡分别计算路由专家和词表投影的一半输出通道。GPU 0 拼接专家结果，词表只合并每张卡的贪心候选。实现见 [Runner](../../src/direct/engine.hpp)、[专家分片](../../src/direct/moe.hpp) 和 [MTP 预测与状态提交](../../src/direct/predictor.hpp)。

图下方以三个草稿 A、B、C 为例。主干接受 A，在第二个位置预测 X，因此本轮输出 A、X，丢弃 B、C。此时状态包含已处理的 A，X 将作为下一轮输入。若草稿全部命中且未遇到 EOS，主干会多给出一个 token。

设计参考 [FreeToken a869142](https://github.com/zihaomu/FreeToken/tree/a869142c42fe2c2aa44831b431b0beff92e91129/python/freetoken) 中的请求表、线性状态池、分块调度和图输入缓冲区。这里独立实现对应的 C++ 数据结构，执行时无需 FreeToken、Radiance 服务或 Python 模型对象。

| 参考设计 | Direct 的实现 |
|---|---|
| `scheduler/table.py` | [Pool](../../src/direct/pool.hpp) 发放槽号和逻辑页映射。预留最坏输出所需页，页不足时让已接纳请求继续推进。 |
| `kvcache/linear_state_pool.py` | [Runner](../../src/direct/engine.hpp) 把 30 个 GDN 递归矩阵、卷积历史和 PLE 历史按槽隔离。复用前清零递归历史，旧 KV 由新请求的位置边界隔离。 |
| `scheduler/prefill.py` 和 `decode.py` | [离线循环](../../src/direct/main.cpp) 每次推进一个输入块或一个新 token。请求结束后槽位可立即复用，输出按输入顺序提交。多槽按轮次交错，仍在一个流上串行执行。 |
| `engine/graph.py` | 每槽固定设备指针、共享临时区。图中包含 40 层、末端投影和 GPU argmax。PLE 选行、输入上传、结果 ID 回读和同步在图外。 |

[加载器](../../src/direct/weights.hpp) 将稠密投影一次展开成 BF16，大部分路由专家仍保留 4 bit。预留 23 GiB 权重区，当前模型在 TP1 关闭 MTP 时实际占用约 20.44 GiB。另有 KV 页池、状态池、算子临时区和 ROCm 库开销。PLE 大表保留在主机文件映射中，每 token 选 16 行，合计 2048 个 BF16 值传给 GPU。冷页缺失会影响实际延迟。

多行稠密投影使用 rocBLAS，单行使用 wave32 GEMV。[MoE](../../src/direct/moe.hpp) 在 GPU 上完成 top-8、分桶、量化、专家投影和合并。多行走已有的 WMMA 路径，单行使用有符号整型点积内核。受保护专家保留 BF16。[QSA](../../src/direct/attention.hpp) 每四个 token 形成一组，超过 512 个完整组后取分数最高的 512 组，同分优先早期位置，末尾未成组的 token 保持可见。

## 原生 Prefill、TP2 和 MTP 的执行细节

- **Prefill**　GPU 按路由分桶，直接列出有效的 16 行 WMMA 计算块。QSA 以 16 字节向量读取索引键。至少 8 行时，8 个相邻查询复用一份键，每行保留自己的可见范围。8 个查询头共用一次 i4r K 解码，V 解码在不足 4 行时由 4 个头共享，其余情况由 8 个头共享。TP1 在分块上限至少 256、显存余量至少 1 GiB 时分配 512 MiB 临时区。实际输入块有 256 行以上才启用，按层展开命中专家的 INT8 查表结果。区间重用，不保留整模展开结果。启动日志的 `prefill_scratch` 表示预留的字节数。
- **Decode 和验证**　单行或严格归约的 2–4 行前向合并 [HC 的两次投影与激活](../../src/direct/ops.hpp)，共享 8,192 维输入。保留逐项乘加顺序和 SiLU 前的两次 BF16 舍入。40 层主干每次单步前向减少 160 次启动。输出头没有注入门，仍走独立投影。
- **TP2**　按输出通道切分每层的路由专家 Gate/Up、Down 和词表投影。每块保留完整 K 维，分界对齐到 trellis 周期。每张卡都把自己的专家查表结果展开成常驻 INT8。权重文件和量化值不变，但两张卡合计使用更多显存。GPU 0 将量化激活和路由元数据传给 GPU 1，取回专家结果后拼接。词表投影每个位置发送 4,096 字节隐藏状态，GPU 1 将自己的 124,160 个 BF16 分数归约成 8 字节的分数和全局 token ID，GPU 0 与本地候选合并。同分时取较小 ID。这个规则也适用于每个草稿和验证位置。每个投影通过两条流和 HIP 事件协调。QSA、GDN、PLE、共享专家、受保护专家和草稿层主体仍由 GPU 0 负责。TP2 的 `peer_projections` 和 `peer_bytes` 统计跨卡投影次数及显式拷贝字节数，不包括加载权重。
- **MTP**　使用模型内置的第 40 号预测层和独立的移位 KV。预填充只建立所需的预测层历史。每轮一次性验证待处理 token 和全部草稿，保持单 token 的归约顺序。命中时推进，首次不匹配时提交主干修正。在输出预算不足一整块时回到逐 token 生成。没有外置草稿模型。
- **GDN**　[递归层](../../src/direct/ops.hpp)的短路径把卷积、Q/K 归一化、V、衰减、更新门和历史推进合到一次启动。Q/K 与扫描的 FP32 累加顺序不变。单行和严格验证的 2–4 行还共用一次输入和门控投影。超过 4 行时并行处理各行，全部读取结束后单独提交最后 3 行历史。
- **MoE 通信**　最多 4 行时，Gate/Up 的 8 路专家复用当前 token 量化后的输入和缩放，每路仍分别写入排序后的目标行。Down 保留 8 路不同输入。GPU 0 发出 Down 后先执行共享专家，在写入受保护专家结果前等待另一半到达。两条流之间仍有完成事件和发布前检查。
- **TP2 分段图**　[图计划](../../src/direct/graph.hpp)按跨卡通信边界切分。一次普通单 token 前向有 40 层各 2 次专家分片和 1 次词表分片，共 81 个交换点。每个交换点捕获主卡准备、主卡独立计算和副卡计算三个子图，结束还有一个主卡尾图。跨卡事件、两次拷贝和完成确认在图外。每次重放都更新实际传输计数，`replays` 统计逻辑前向次数。Prefill 和合批 Decode 继续用显式流。
- **状态回滚**　为一轮内每个候选前缀暂存 GDN 矩阵、卷积和 PLE 历史。验证结束只提交接受位置对应的版本。QSA 页以提交位置限定可见范围，保留最近八行原始索引键，用于跨四行边界回滚。预测层用主干隐藏状态重写接受前缀。TP1 可分别捕获提案图、验证图和最后的单步图，`replays` 汇总图启动次数。

## 验证与未覆盖范围

将构建参数中的 `BUILD_TESTING` 改为 `ON` 并构建全部目标，可在空闲 GPU 上运行 `ctest --test-dir build-direct --output-on-failure`。仓库的完整测试套件额外需要 Python。单独构建和使用 ID 程序无此要求。固定模型复测命令见[实测报告](../../benchmarks/results/20261224-direct-parallel/README.md)。

CLI 支持 TP1、TP2、贪心、可选 MTP 和关闭 MTP 时的离线交错请求。多请求合批 Decode、HTTP、跨请求共享前缀与 SSD 快照使用[独立服务](service.md)调用同一份 Direct 库。[服务测试报告](../../benchmarks/results/20261224-service/README.md)单列了并发、恢复和故障测试。DFlash2 尚未接入 Direct。
