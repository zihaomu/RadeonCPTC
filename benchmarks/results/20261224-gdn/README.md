# Direct 的 GDN 融合、MoE 传输与双卡分段图

[执行细节](../../../docs/native-engine/direct.md) · [服务参数](../../../docs/native-engine/service.md) · [上一阶段](../20261224-decode/README.md) · [跟踪表](../../../docs/native-engine/progress.md)

**单卡 14 对热请求的 Decode 中位加速为 3.0%，13 对变快。** 8K 有 4 对，Decode 从 44.44 到 45.87 tok/s。Prefill 的配对中位数基本持平。以下区分整模计时、包布局计算和双流功能测试。

## TP1 整模对照

Qwen4-35B-A3B，CPTC4 Down、MAD Gate/Up，i4r KV，BF16 索引，单 R9700 32 GiB，HIP Graph，贪心，MTP0，单槽，512 token 分块。模型、分词器和 ROCm 10.1 容器与[上轮环境](../20261224-service/README.md)一致。基线为 [be4cab3](https://github.com/zihaomu/RadeonCPTC/commit/be4cab3)，完整执行器为 [9a938bd](https://github.com/zihaomu/RadeonCPTC/commit/9a938bd)。

| 输入 | 热请求对数 | Prefill，原版 → 新版 | Decode，原版 → 新版 | 配对 Decode 变化 | 引擎总时间 |
|---|---:|---:|---:|---:|---:|
| 128 token | 6 | 581 → 576 | 46.41 → 46.91 | +1.0% | 2.27 → 2.25 s |
| 2,112 token | 4 | 1,494 → 1,525 | 44.96 → 46.17 | +2.5% | 3.54 → 3.45 s |
| 8K | 4 | 1,766 → 1,771 | 44.44 → 45.87 | +3.4% | 6.80 → 6.70 s |

[逐请求数据](tp1.json)记录四次进程启动，顺序为旧、新、新、旧。每次先跑一条 128 token 预热，再测七条同序输入。固定生成 96 枚，Decode 用 95 除以首枚以后的耗时。速率单位为 tok/s，绝对值取各版本中位数。变化先逐条配对再取中位数。引擎计时不含加载和 HTTP。重复请求来自同一进程，样本并非独立任务。仅验证本机，这轮没有测 128K。

[两次原版启动](controls.json)的热请求 Decode 中位数为 45.24 和 45.31 tok/s。两次整体相差约 0.17%，个别请求波动更大。[仅融合 GDN 输入准备](gdn-inputs.json)的四进程对照为 +1.8%，14 对全部变快。完整版本还改了投影启动与专家调度，两个批次之间不能直接相减归因。

## GDN

[第一步](https://github.com/zihaomu/RadeonCPTC/commit/7c48f9e)把卷积、输入整理、历史读写、Q/K 归一化和衰减、更新门准备从 5 次启动减到短序列 1 次、长序列 2 次。每个线程独占一个通道，短序列用寄存器推进历史，验证时把每个前缀写到候选缓冲区。长序列在全部读完旧历史后提交末尾三行。

[第二步](https://github.com/zihaomu/RadeonCPTC/commit/1e482e3)用同一个计算网格投影 12,288 行输入及 64 行门控。单 token 一次主干前向的 30 层 GDN 共减少 150 次内核启动。扫描的 FP32 状态更新、归约次序和 BF16 舍入保持原样。大块稠密投影仍由 rocBLAS 处理。

## MoE

[实现](https://github.com/zihaomu/RadeonCPTC/commit/9b9272e)将同一 token 的 Gate/Up 输入只量化并发送一次，8 条路由共用，Down 保留不同路由的激活。短包不再发送分桶尾指针和 WMMA 分块表。GPU 0 在等待 Down 的另一半之前计算共享专家，受保护专家仍在合并后覆盖自己的行。卡间投影次数没有改变，尚需测实际等待时间。

| 每次前向行数 | 原版字节 | 新版字节 | 减少 |
|---|---:|---:|---:|
| 1 | 49,664 | 32,256 | 35.1% |
| 2 | 95,744 | 62,976 | 34.2% |
| 3 | 141,824 | 94,208 | 33.6% |
| 4 | 188,416 | 124,928 | 33.7% |

[按布局计算的流量](packet-layout.json)覆盖一层 Gate/Up 和 Down 两次收发，包括 256 字节地址对齐。不含词表、启动加载和长段 Prefill。单行 Decode 经过 40 层合计少传 696,320 字节。减少的传输量无法直接换算成端到端提速。

**加上 Prefill 和词表后，整段传输的降幅明显小于 35.1%。** 按下方固定输入的 8 条请求合计，包含预热，假设输出与草稿接受情况不变。旧版计数来自[上轮双卡测试](../20261224-decode/README.md)，新版按布局推算。长段 Prefill 仍用展开格式。

| 模式 | 旧版双卡实测字节 | 新版预计字节 | 预计降幅 |
|---|---:|---:|---:|
| MTP0 | 40,567,519,232 | 40,038,316,032 | 1.30% |
| MTP3 | 41,336,963,552 | 40,570,438,112 | 1.85% |

## 分段 HIP Graph

双卡在 `--tp 2 --graph` 下按通信边界捕获计算，默认仍为显式流。每次交换包含主卡准备、副卡计算和主卡独立计算，末尾另有主卡尾图。常规单步为 81 处交换、244 段设备图。事件和 P2P 拷贝在图外显式提交。每次重放读取实时输入、路由和页表，更新真实收发计数。`replays` 统计逻辑前向，不是子图数。MTP 的提案、验证和最后单步各自捕获。合批 Decode 与 Prefill 沿用显式调度。

[GPU 测试](../../../tests/direct_gpu.hip)在同一设备的两条流上反复更换输入、模拟三次交换，检查结果、计数和未配对操作的捕获清理。另核对 1–4 行的两个 GDN 投影、1–128 行选定长度的 GDN 特征、历史和候选版本、四个 token 非顺序路由的紧凑输入与展开输入。共 27 项 CTest 通过。

## 正确性与适用范围

[单卡正式服务](matrix.json)每个 MTP 深度独立启动，走单槽 Graph。每组 11 条请求、238 枚输出，逐 ID 和停止原因均与冻结的贪心结果相同。每个深度的轮次、提案数、接受数和图重放数均与上一版 TP1 相同，包括提前 EOS 和重复输入。MTP1、2、3 分别接受 99/132、113/214、121/291 个提案。另用四槽 Rust 服务验证 HTTP、SSE、无效选项、长短并发和取消。完成 18 条，取消 1 条，实际最大批次为 4。

[两条 HIP 流的整模检查](two-stream.json)只使用**一张** R9700。临时测试构建在同一设备上运行两份分片，把跨卡拷贝换成设备内拷贝。两份 INT8 专家缓存不能同时装进这张卡，测试时把两份压缩分片留在显存，按当前路由展开到独立的暂存区。正式包仍使用两张卡和常驻 INT8 分片。此前尝试将第二份分片映射到主存，在加载阶段中止，未取样。

从 11 条请求中选取索引 0、5、6、7、10，包含提前 EOS 和重复输入。分段图 MTP0–3、显式流 MTP0 和 MTP3 各生成 100 枚 token。每组与单卡的输出、停止原因、轮次和接受结果一致。逐次检查分段图重放数，显式流的重放数为 0。六组投影与字节计数均符合布局计算。另用该临时构建测试两槽 HTTP 和 SSE，完成 18 条，取消 1 条，最大批次为 2。所有双流记录只用于功能验证，不报告速度。

**仍需双卡实测。** 本轮共享主机未取得两张同时空闲的 R9700。单卡检查不能验证跨设备事件、直接访问、实际链路等待、每卡显存峰值或设备故障后的排空。TP2 Graph 默认关闭，TP2 仍不支持 `--packed-prefill`。需在两卡上核对输出、传输计数、捕获与重放时间，并完成故障注入和多槽服务测试。

## 复测

分别从对照版本和当前版本按[服务指南](../../../docs/native-engine/service.md)构建。设置 `OLD` 和 `NEW` 为两个 `rcptc-direct` 可执行文件的绝对路径，设置 `MODEL` 与 `TOKENIZER`，指定空闲 R9700 的 HIP 序号。下面的单卡示例使用同一个测量程序和固定输入。

```bash
set -eu
export PYTHONPATH="$PWD/python"
RUN=$(mktemp -d)
python3 benchmarks/direct_decode.py prepare "$TOKENIZER" "$RUN/perf.ids"
for label in a0 b0 b1 a1; do
    exe=$OLD
    if [[ $label == b* ]]; then exe=$NEW; fi
    "$exe" "$MODEL" --graph --bf16-index --context 16384 --chunk 512 --max-new 96 \
        < "$RUN/perf.ids" > "$RUN/$label.jsonl"
done
python3 benchmarks/direct_decode.py score "$RUN" "$RUN/perf.ids" a0 b0 b1 a1 --graph \
    > "$RUN/tp1.json"
```

双卡需要选择一对空闲且支持双向 HIP P2P 的 R9700。在上述同一终端重新设置 `HIP_VISIBLE_DEVICES` 并运行下面的命令。每轮六次启动，顺序为旧版、显式、分段图、分段图、显式、旧版。

```bash
for depth in 0 3; do
    python3 benchmarks/direct_tp2.py "$OLD" "$NEW" "$MODEL" "$RUN/perf.ids" \
        "$RUN/tp2-$depth" --mtp "$depth" > "$RUN/tp2-$depth.json"
done
```

[验收工具](../../direct_tp2.py)要求全部 ID、停止原因、接受数、提案数和轮次一致，并检查首次捕获、重放次数、投影计数与总传输字节数。任何不符都会终止计分。保留六次启动的日志和原始结果，复测时使用新目录。
