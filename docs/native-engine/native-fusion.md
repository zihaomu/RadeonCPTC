# Direct 双卡回传、稠密投影和状态提交

2026-12-25 · [后续双卡同步与推测验证](verification-prefix.md) · [上一轮验证窗口](verification-windows.md) · [分项实测和计数复核](../../benchmarks/results/20261225-fusion/README.md)

本轮以 `56d27e9` 为基线，继续用 Rust/Tokio 调度、原有 C ABI、C++ Direct 和 RDNA4 HIP。模型保持 MAD Gate/Up、CPTC4 Down 和 i4r KV。专家执行缓存仍在加载时按原码本展开。无需重转模型、修改 tokenizer 或迁移会话文件。所有新开关默认关闭，在创建执行器前设置为 1。调试时先确认没有遗留的稠密 INT8 或分头选项。

## 1. 双卡如何少传一半专家结果

[主卡和副卡](../../src/direct/peer.hpp)仍按专家号 0–127 和 128–255 分工。每个 token 路由给八个专家，Down 的一行输出是 2,048 个 BF16 值。过去副卡每个 token 固定返回 32 KiB，无论自己计算了几行。现在 `RCPTC_TP_SPARSE_REPLY` 只让副卡写入它实际负责的行。主卡覆盖的受保护 BF16 专家也从回传中剔除。若一行 token 有三个有效远端专家，就只返回 12 KiB。

| 开关 | 生效条件 | 执行方式 |
|---|---|---|
| `RCPTC_TP_SPARSE_REPLY` | TP2 和 `RCPTC_TP_EXPERTS` | 通过 P2P 按路由选择回写行。预填充、普通步和图重放都用设备端判断。 |
| `RCPTC_ROUTE_FUSE` | 完整专家归属、最多 8 行且该层无受保护专家 | 路由时写入原始顺序，跳过分桶内核，移除 1 KiB 的分桶表。 |
| `RCPTC_DOWN_SEND` | 已开按需回传、最多 8 行 | 副卡 Down 在 LDS 组合 128 字节的连续输出，直接写主卡。较长输入仍由 WMMA 计算后按需回传。 |
| `RCPTC_EXPERT_TILE` | 完整专家归属和 `RCPTC_MOE_FUSE` | 每组 16 个线程共用输入并计算 16 列，使用 DPP 指令做整数归约。与直接回写组合时使用分块 Down。 |

[路由和输出内核](../../src/direct/moe.hpp)保留主卡的完整寻址空间，不在主机端取回动态长度。旧行可以留在暂存区，最终合并由本轮专家 ID、排列和保护位图选择来源。双方仍通过原来的事件和图边界同步。副卡对每个返回的完整行计数一次。读取容量统计时才读取该计数，普通计算轮没有新增 CPU 同步。统计中的 `peer_bytes` 包含发送、有效回包和词表交换，表示软件载荷，不含 PCIe 协议成本。

## 2. 降低 GDN、HC 和 QSA 的短行开销

此前的 W8A8 稠密替换改变了贪心结果，因此这轮沿用 BF16 权重和 FP32 乘加顺序。各项可单独打开。长提示的稠密 GEMM 继续走原有 rocBLAS 路径。

| 开关 | 作用 |
|---|---|
| `RCPTC_DENSE_PAIR` | [GDN](../../src/direct/ops.hpp) 的输入、门控和输出投影及 QSA 输出投影每个 wave 计算相邻两列，复用激活读取及 BF16 转换。 |
| `RCPTC_QSA_PROJECT` | [QSA](../../src/direct/attention.hpp) 的查询和门控、K、V、稀疏索引输入共用一次网格启动，维持四个输出布局。 |
| `RCPTC_HC_WAVE` | HC 下投影分配更小的工作组。上投影把四路门控交给不同 wave，按原顺序合并。 |
| `RCPTC_LOCAL_NORM` | 每线程保留八个 HC 归一化输入，以及最多九个 QSA softmax 分数，省去中间分子的整行写回和重读。 |

这些方法可以降低部分读取或启动开销，也会占用更多寄存器。不能从少读一次激活直接推算显存带宽或墙钟时间收益。

## 3. 专家和状态融合的范围

`RCPTC_SHARED_FUSE` 作用于单卡和完整专家归属的短行路径。共享专家的 Gate、Up、激活和标量门在同一网格中产生。共享 Down 的 BF16 结果直接进入按原顺序执行的八路加权归约。若启用 `RCPTC_HC_JOIN`，还会一并更新四路残差。路由专家的 Gate/Up、FWHT 和量化仍由上轮 `RCPTC_MOE_FUSE` 处理。路由专家的 Down 依赖所有量化组，它与 Gate/Up 之间仍有内核边界。

`RCPTC_COMMIT_FUSE` 与 `RCPTC_GDN_REPLAY` 同时使用。[提交](../../src/direct/predictor.hpp)在一个网格中执行 GDN 前缀回放、三行卷积历史更新及九行 PLE 历史更新。分头模式的[副卡](../../src/direct/heads.hpp)只提交自己的 GDN 和卷积。各线程按通道从早到晚移动活跃历史。被拒绝的后缀没有机会覆盖已提交数据。KV 的位置控制、草稿缓存更新和最终采样仍然独立。

| 8 行试算的逻辑记录量 | 上轮 | 本轮 |
|---|---:|---:|
| GDN 键、更新系数和衰减 | 5.65 MiB | 5.65 MiB |
| 30 层卷积 | 22.50 MiB | 3.75 MiB |
| PLE | 2.25 MiB | 0.25 MiB |
| 合计 | 30.40 MiB | 9.65 MiB |

表中是未分头主卡的有效记录量。卷积只记录原始 BF16 新输入，PLE 只记录新增的 FP32 归一化行。正式状态、图、权重和分配器预留不在表内。

## 4. 复现

按[原生运行说明](direct-optimization.md)准备 `MODEL`、`RUN`、七枚草稿的 DFlash2 权重和测试输入。在两张空闲且支持双向 P2P 的 R9700 上运行。以下命令只针对 Direct。服务端加载同一动态库时可沿用这些环境变量。

```bash
run_case() {
    local name=$1
    shift
    rcptc-direct "$MODEL" --bf16-index --context 16384 --chunk 512 --graph \
        --max-new 96 "$@" <"$RUN/perf.ids" >"$RUN/$name.jsonl" 2>"$RUN/$name.log"
}
run_case oracle --tp 1 --mtp 0
export RCPTC_GRAPH_COPY=1 RCPTC_GDN_REPLAY=1 RCPTC_HC_JOIN=1 RCPTC_WIDE_VERIFY=1
export RCPTC_TP_EXPERTS=1 RCPTC_MOE_FUSE=1 RCPTC_DRAFT_Q4=1 RCPTC_HEAD_SCREEN=1
export RCPTC_TRACE_WIDTHS=1
run_case fixed-base --tp 2 --dflash2 "$RUN/draft.bin"
RCPTC_ADAPTIVE=1 run_case final-control --tp 2 --dflash2 "$RUN/draft.bin"
export RCPTC_TP_SPARSE_REPLY=1 RCPTC_ROUTE_FUSE=1
RCPTC_LOCAL_NORM=1 RCPTC_QSA_PROJECT=1 RCPTC_COMMIT_FUSE=1 \
    run_case fixed-new --tp 2 --dflash2 "$RUN/draft.bin"
RCPTC_DOWN_SEND=1 RCPTC_HC_WAVE=1 RCPTC_QSA_PROJECT=1 RCPTC_COMMIT_FUSE=1 \
    run_case fixed-tune --tp 2 --dflash2 "$RUN/draft.bin"
export RCPTC_ADAPTIVE=1
run_case routing --tp 2 --dflash2 "$RUN/draft.bin"
RCPTC_DOWN_SEND=1 run_case down --tp 2 --dflash2 "$RUN/draft.bin"
RCPTC_DOWN_SEND=1 RCPTC_HC_WAVE=1 RCPTC_QSA_PROJECT=1 RCPTC_COMMIT_FUSE=1 \
    run_case tune --tp 2 --dflash2 "$RUN/draft.bin"
python3 benchmarks/direct_windows.py "$RUN/oracle.jsonl" \
    "$RUN"/{fixed-base,fixed-new,fixed-tune,final-control,routing,down,tune}.jsonl >"$RUN/report.json"
```

为复测固定宽度，保持 `RCPTC_ADAPTIVE` 未设置，逆序运行 fixed-tune、fixed-new、fixed-base，每次写入新的输出文件。运行 fixed-base 时还需取消 `RCPTC_TP_SPARSE_REPLY` 和 `RCPTC_ROUTE_FUSE`。自适应组 tune 再独立启动一次。记录中 a2 和 a3 使用旧版 `56d27e9`，final-control 使用新版关闭本轮开关。

在 [GPU 测试](../../tests/direct_gpu.hip)中覆盖全本地、全远端、全保护、混合和跨重放变化的路由，检查 1、2、3、4、8 行投影、16/32 头、所有 1–8 行前缀、QSA 的 2,048–2,051 个有效位置以及归约前后的舍入。用真机逐 ID 回归检查模型层面的组合行为。
