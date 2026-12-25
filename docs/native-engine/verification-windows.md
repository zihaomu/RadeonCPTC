# Direct 验证宽度与状态提交

2026-12-24 · [后续双卡回传和状态融合](native-fusion.md) · [单卡与双卡实测](../../benchmarks/results/20261224-windows/README.md) · [上阶段性能对照](engine-comparison.md) · [原生执行器跟踪](direct-optimization.md)

这轮改动限于 C++ Direct 和 HIP 执行路径。Rust/Tokio 继续负责请求、排队、取消和 HTTP，沿用原 C ABI。沿用 Qwen4-35B-A3B 的 MAD Gate/Up、CPTC4 Down 混合权重和 i4r KV，无需重转模型。TP2 的常用执行缓存仍在加载时将专家码字通过查找表展开为 INT8。以下开关默认关闭，按进程设置为 1，逐项测试。Rust 服务加载同一动态库时也会读取这些变量。

## 实现边界

| 方向 | 开关 | 实际行为 |
|---|---|---|
| 专家归属 | `RCPTC_TP_EXPERTS` | TP2 按专家编号各持有 128 个完整专家。主卡发送每个 token 的一次量化输入、路由和分块数据，两张卡各自在本地完成 Gate/Up 和 Down。每层一次往返，按原始路由次序合并。受保护 BF16 专家始终由主卡覆盖。 |
| 专家融合 | `RCPTC_MOE_FUSE` | TP2 通道切分时直接读取副卡的 Up 回包，融合激活、FWHT128 和量化。专家归属模式在 1–8 行时把成对的 Gate/Up 投影保留在 LDS 到量化结束。Down 仍有独立启动。 |
| GDN | `RCPTC_GDN_REPLAY` | 验证时逐行写下 FP32 键、已求得的更新系数和衰减，只重放被接受的前缀。支持 TP1、TP2 和分头。卷积、PLE 仍按版本选取。 |
| 8 行验证 | `RCPTC_WIDE_VERIFY` | BF16 目标词表投影一次处理 8 行，减少一次分片遍历。通道切分时将 64 条路由也纳入输入广播，保留强制 WMMA 和即时解码的原路径。 |
| 低比特草稿 | `RCPTC_DRAFT_Q4` | 主卡使用每 128 个权重一组的对称 INT4 和每行 INT8 激活，通过 RDNA4 整数点积供 MTP 和 DFlash2 提案。双卡初始化时分条读取副卡半份词表。 |
| 目标词表 | `RCPTC_HEAD_SCREEN` | 每卡保存额外 INT8 索引，通过分数上下界筛选，回到原 BF16 权重精算所有有机会获胜的候选。保留并列项并按全局 ID 决胜。要求目标词表为 BF16。 |
| HC 融合 | `RCPTC_HC_JOIN` | 短行注意力残差与下次 HC 归一化合并，保留 BF16 舍入点。专家路径直接消费对端回包，在同一内核完成路由加权、共享分支和四路残差写回。 |
| 自适应验证 | `RCPTC_ADAPTIVE` | 在当前草稿模型内按吞吐选宽度，并给每个宽度单独捕获 HIP Graph。普通步同步更新草稿上下文。 |
| 观测 | `RCPTC_TRACE_WIDTHS` | 在请求结束时向标准错误输出每种宽度的调用数、有效产出和累计微秒。只观测时不改变策略。 |

专家归属模式与 `RCPTC_TP_PACKED`、`RCPTC_TP_WMMA` 互斥。它把两次跨卡任务合为一次，但回复仍按所有已路由行分配，包括本卡不需要的行。通信次数减少不保证总字节数或整轮等待下降。使用 [专家内核](../../src/direct/moe.hpp)与[权重加载器](../../src/direct/weights.hpp)可检查归属和保护专家处理。

## 正确性和代价

### GDN

一行的原始试算写入 30 × 32 × 128 × 128 个 FP32 元素，合计 60 MiB。[回放](../../src/direct/ops.hpp)保存 30 × (2,048 + 4,096 + 32) 个 FP32 元素。8 行的候选矩阵由 480 MiB 缩为约 5.65 MiB 的更新记录，分头时每张卡按相同固定步长预留。正式状态仍常驻，提交时读取正式状态，依次执行衰减和更新，最后写回一次。数值检查必须覆盖每一个接受长度，不能只看最后一行。暂存量不等于硬件带宽，也不包含卷积、PLE 和提交成本。

### 两种词表头

[草稿投影](../../src/direct/draft_head.hpp)对 248,320 × 2,048 的词表使用约 257.66 MiB，包含比例因子。DFlash2 在 TP2 时可以省去主卡额外的 970 MiB BF16 副本。MTP 则新增了这份低比特权重。它允许改变草稿选择。最终目标选择由独立路径完成。

[目标筛选](../../src/direct/screen.hpp)将原输入和权重表示为近似向量与误差之和。若输入与权重的误差范数分别为 δx 和 δw，Cauchy–Schwarz 不等式给出的点积误差界为

```text
δx · ‖w‖₂ + δw · (‖x‖₂ + δx)
```

多行验证共用同一批 INT8 权重。先在每 1,024 个词表项内求最大下界，再归约各块结果，得到每行的筛选阈值。每个分片都要独立通过此步骤。

内核为 FP32 归约、尺度还原及极小值增加裕量，非有限界退回重算。只剔除 BF16 上界严格低于本分片最大下界的项，其余用原有累加顺序计算。筛选只服务贪心 argmax，不输出完整 logits。测试检查幸存分数、并列、跨卡合并和最终序列。实测一致性只覆盖已跑的样本。

### 调度和测量

[宽度策略](../../src/direct/width.hpp)的单位是目标行数，包含锚点。MTP3 在 1、2、4 中选择，DFlash2 在 1、4、8 中选择。先用真实生成步试用各个合法宽度，再比较有效产出与耗时的指数移动平均值之比。每 12 次调用轮换探测备选。请求之间不共用接受历史。每种宽度的计时从准备输入到提交完成，减去首次图捕获时间。CLI 的 Decode 仍包含实际请求内发生的捕获。

DFlash2 的非因果草稿主体保持 8 行。选 4 行时只提取前 3 个候选，缩短目标验证，并在 Q4 模式下缩短草稿词表投影。1 行不提案。当前 MTP 与 DFlash2 继续分别加载，不在一个会话中热切换。

## 复测方法

沿用[上轮模型及输入准备](direct-optimization.md)。在两张空闲且支持双向 P2P 的 R9700 上，用同一份提示、同一份权重和相同生成上限分别运行。先检查环境中没有遗留的实验变量。

```bash
run_case() {
    local label=$1
    shift
    rcptc-direct "$MODEL" --bf16-index --context 16384 --chunk 512 --graph \
        --max-new 96 "$@" <"$RUN/perf.ids" >"$RUN/$label.jsonl" 2>"$RUN/$label.log"
}
run_case oracle --tp 1 --mtp 0
export RCPTC_GRAPH_COPY=1 RCPTC_TRACE_WIDTHS=1
run_case control --tp 2 --dflash2 "$RUN/draft.bin"
RCPTC_WIDE_VERIFY=1 run_case wide --tp 2 --dflash2 "$RUN/draft.bin"
RCPTC_GDN_REPLAY=1 RCPTC_HC_JOIN=1 RCPTC_WIDE_VERIFY=1 \
    RCPTC_TP_EXPERTS=1 RCPTC_MOE_FUSE=1 RCPTC_DRAFT_Q4=1 \
    RCPTC_HEAD_SCREEN=1 RCPTC_ADAPTIVE=1 \
    run_case combined --tp 2 --dflash2 "$RUN/draft.bin"
python3 benchmarks/direct_windows.py "$RUN/oracle.jsonl" \
    "$RUN"/{control,wide,combined}.jsonl >"$RUN/report.json"
```

[统计工具](../../benchmarks/direct_windows.py)以首个请求为预热，比较时保留它的 ID 和停止原因，测速时剔除它。每条请求首枚计入 Prefill。图模式下按重放计数识别普通尾步和接受 EOS 的情况，检查每个宽度的调用总数与实际提案数。传输和宽度日志是整个进程的计数，包含预热。

想单独复测固定宽度下的跨卡变更，可在上方 `wide` 和 `combined` 之间插入以下命令。将 `joins` 和 `owner` 也加到统计工具的输入列表。两组均保留 BF16 词表、7 枚草稿和同一条普通尾步路径。

```bash
RCPTC_GDN_REPLAY=1 RCPTC_HC_JOIN=1 RCPTC_WIDE_VERIFY=1 \
    run_case joins --tp 2 --dflash2 "$RUN/draft.bin"
RCPTC_GDN_REPLAY=1 RCPTC_HC_JOIN=1 RCPTC_WIDE_VERIFY=1 RCPTC_TP_EXPERTS=1 \
    run_case owner --tp 2 --dflash2 "$RUN/draft.bin"
```
