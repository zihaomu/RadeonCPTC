# Direct 双卡同步与推测验证

2026-12-25 · [分项实测](../../benchmarks/results/20261225-verify/README.md) · [前一轮回传与融合](native-fusion.md)

本轮保持 Rust/Tokio 调度、C ABI、CPTC4 Down、MAD Gate/Up 和 i4r KV。所有新增调优开关默认关闭，加载模型前设置。原始权重、会话格式和采样接口保持兼容。

## 主卡在哪里等待副卡

完整专家归属的 TP2 在每层 MoE 发出一份带路由信息的请求。副卡处理归它所有的专家，主卡处理另一半及共享专家，两侧算完再做有序归约。40 层结束后还要合并两侧的词表结果。每轮验证共有 41 个交汇点，验证八个位置只需做一遍。此计数限定于未按头切分、开启八行词表的 DFlash2 配置。分头 GDN、QSA 以及某些 MTP 配置还有其他交汇点。

| 开关 | 实现与限制 |
|---|---|
| `RCPTC_LATE_JOIN` | 在专家整块分卡时，把受保护行的 BF16 分发和计算安排在主卡等待前。两张卡的输出缓冲区独立，最终归约仍在等待之后。 |
| `RCPTC_LOCAL_FIRST` | 图重放时主卡先记录就绪事件并提交本地计算，再切换设备提交远端图。用于验证提交顺序的影响。 |
| `RCPTC_VOCAB_STRIPE` | 加载时在两半词表之间交换交替的 32 行。按逆映射比较全局词 ID，保证同分时选择较小 ID。草稿头读取、重排和非量化草稿也恢复原始顺序。无需额外常驻权重。 |
| `RCPTC_TRACE_JOINS` | 每八次有跨卡依赖的图重放，在主卡流上为每个等待插入一对 HIP 事件，并附加一个空事件区间。在原有的结果回读完成后取样。 |

[图重放](../../src/direct/graph.hpp)保留 ready 和 done 依赖、逐步错误处理与最终副卡确认。空事件区间用来判断测量量级，不能精确扣除。等待中还可能有主机提交空档、两卡计算偏差及数据未就绪的时间。插入事件会改变执行，开启诊断的运行与正式测速分列。主卡 41 个区间按同一次调用求和，再统计各次调用的中位数。第 0 至 39 项对应 MoE，第 40 项对应词表。其他配置需要重新核对顺序。

## 八行验证

| 开关 | 实现与限制 |
|---|---|
| `RCPTC_EXPERT_WMMA8` | 配合 `RCPTC_TP_EXPERTS`，仅在严格八行验证中生效。用一个工作组处理 64 条路由，生成专家区间、排列、输入行号和非空 tile。相同专家的多个 token 复用 WMMA 权重块，只有负责该专家的卡做 Gate/Up 激活。分桶需要额外元数据，此时不走无分桶直排和短行 Down 直写。 |
| `RCPTC_GATE_PAIR8` | 专家分卡的八行验证中，每组 16 个线程同时算同一列 Gate 和 Up，共享输入和缩放，仍按原分组顺序累加。增加工作组数量，保留一次 BF16 暂存。与 WMMA 专家同时设置时，八行优先用 WMMA。 |
| `RCPTC_SCREEN_WMMA` | 配合 `RCPTC_HEAD_SCREEN`。把已有 INT8 辅助索引按 16 个词和 16 个 K 值交错存储。每个 wave 用 RDNA4 WMMA 一次处理最多八行，短行只复制有效输入。没有增加索引空间。 |
| `RCPTC_SCREEN_REDUCE` | 配合 `RCPTC_HEAD_SCREEN`。wave 先投票筛出上界达到阈值的候选，再按原 BF16 点积顺序精算并直接归约到每 256 词的局部赢家。远端中间缓冲区和仍被读取的输入包分开。 |

[八行路由](../../src/direct/moe.hpp)利用同一 token 的八个专家互异这一性质。每个专家在窗口中最多出现八次，因此一个 16 行 tile 足够。保护专家覆盖、原始 token 排列和最终 FP32 累加顺序不变。

[词表索引](../../src/direct/screen.hpp)的 INT32 点积绝对值最多为 `2048 × 127²`，整数归约顺序不会影响结果。BF16 权重和原始精算仍决定目标 token。筛选测试覆盖全零输入、同分、分片与多种验证宽度。

## 草稿接受与验证宽度

`RCPTC_PREFIX_WIDTH` 仅作用于 DFlash2，会启用自适应状态维护。它在[草稿选择器](../../src/direct/dflash.hpp)的前驱偏置生效后计算每个位置在 16 个候选中的归一化最高分，与 ID 一起传回。该分数只是草稿模型的置信信号，实际接受由目标模型逐 token 核对。

[宽度策略](../../src/direct/width.hpp)按请求独立维护两组、每组四个置信区间。前三个草稿和后四个草稿分开统计。每个位置只在前面全部匹配时才观测，记录首个失败后停止。每组使用四次等效观测的初始估计，累计到 32 次时把旧计数减半。请求之间不共享样本。

对于宽度 `w`，预期提交量为 `1 + p₁ + p₁p₂ + … + p₁…p(w−1)`。当可用预算至少为八时，先生成七枚草稿，再决定验证四行或八行。比较预期提交量和实测整轮时间的比值。两种宽度各有两次观测前，初始八行与四行时间比设为 1.25，之后限制在 1.05 至 1.60。尾部预算缩为 4、2、1 行，保证不越过最大生成长度。以上参数属于实验设置。

`RCPTC_DRAFT_RERANK` 配合 DFlash2 的 `RCPTC_DRAFT_Q4`，用相同的草稿隐藏状态和原始 BF16 输出头重算 INT4 选出的 16 个词，然后加前驱偏置。它无法找回被排除在前 16 之外的词。TP2 在加载时将副卡的半份输出头复制到主卡，增加 **485 MiB**，避免每次草稿额外跨卡。TP1 直接复用本地完整输出头。

使用 `RCPTC_TRACE_WIDTHS=1` 可查看每个宽度的实际调用和总产出。`draft_rows` 表示选择器生成的草稿位置数（本轮 INT4 头也只投影这些位置），`proposed` 表示送入目标验证的草稿数，二者相差 `4 × shortened`。直方图 `counts` 依次记录提交一到八枚的次数，包括普通单步。`RCPTC_TRACE_PHASES=1` 记录推测轮的草稿、验证和提交主机墙钟区间，分别剔除图捕获时间。验证含 PLE 准备和目标结果回读，提交含接受判定及缓存更新。尾部普通步不计入三个区间。额外计时只用于诊断。

## 复现方法

按[模型与草稿准备](direct-optimization.md)生成 `$RUN/perf.ids` 和 `$RUN/draft.bin`。另用[独立问题集](../../benchmarks/verification_mix.py)生成一条预热及十二条不重复任务。从干净环境开始，每次改变开关都重新启动进程。测量在两张支持双向 P2P 的 gfx1201 上完成，需预先分配空闲设备。

```bash
export PYTHONPATH="$PWD/python"
python3 benchmarks/verification_mix.py "$TOKENIZER" "$RUN/mix.ids"

run_verify() {
    local fixture=$1 name=$2
    shift 2
    rcptc-direct "$MODEL" --bf16-index --context 16384 --chunk 512 --graph \
        --max-new 96 "$@" <"$RUN/$fixture.ids" >"$RUN/$name.jsonl" 2>"$RUN/$name.log"
}
run_verify perf oracle --tp 1 --mtp 0
run_verify mix mix-oracle --tp 1 --mtp 0

export RCPTC_GRAPH_COPY=1 RCPTC_TRACE_WIDTHS=1 RCPTC_WIDE_VERIFY=1
export RCPTC_GDN_REPLAY=1 RCPTC_COMMIT_FUSE=1 RCPTC_HC_JOIN=1
export RCPTC_TP_EXPERTS=1 RCPTC_MOE_FUSE=1 RCPTC_TP_SPARSE_REPLY=1
export RCPTC_ROUTE_FUSE=1 RCPTC_LOCAL_NORM=1 RCPTC_QSA_PROJECT=1
export RCPTC_DRAFT_Q4=1 RCPTC_HEAD_SCREEN=1
dual_verify() {
    run_verify "$1" "$2" --tp 2 --dflash2 "$RUN/draft.bin"
}
dual_verify perf fixed
with_verification_kernels() {
    RCPTC_LATE_JOIN=1 RCPTC_VOCAB_STRIPE=1 RCPTC_SCREEN_WMMA=1 RCPTC_SCREEN_REDUCE=1 \
        dual_verify "$@"
}
dual_verify perf locked
with_verification_kernels perf kernels
with_verification_kernels perf kernels-r
dual_verify perf locked-r
RCPTC_TRACE_JOINS=1 dual_verify perf trace
RCPTC_TRACE_JOINS=1 RCPTC_VOCAB_STRIPE=1 dual_verify perf stripe-trace
RCPTC_EXPERT_WMMA8=1 dual_verify perf route
RCPTC_GATE_PAIR8=1 dual_verify perf paired
RCPTC_SCREEN_WMMA=1 dual_verify perf screen
RCPTC_SCREEN_REDUCE=1 dual_verify perf reduce

export RCPTC_ADAPTIVE=1
dual_verify perf control
RCPTC_PREFIX_WIDTH=1 with_verification_kernels perf joint
RCPTC_PREFIX_WIDTH=1 with_verification_kernels perf joint-r
dual_verify perf control-r
RCPTC_PREFIX_WIDTH=1 dual_verify perf policy
RCPTC_PREFIX_WIDTH=1 RCPTC_DRAFT_RERANK=1 dual_verify perf reranked
dual_verify mix mix-base
RCPTC_PREFIX_WIDTH=1 dual_verify mix mix-policy
RCPTC_PREFIX_WIDTH=1 with_verification_kernels mix mix-joint
dual_verify mix mix-base-r
python3 benchmarks/direct_windows.py "$RUN/oracle.jsonl" \
    "$RUN"/{fixed,trace,stripe-trace,route,paired,screen,reduce,control,policy,reranked}.jsonl
python3 benchmarks/direct_windows.py "$RUN/oracle.jsonl" \
    "$RUN"/{locked,kernels,kernels-r,locked-r,control,joint,joint-r,control-r}.jsonl
python3 benchmarks/direct_windows.py "$RUN/mix-oracle.jsonl" \
    "$RUN"/{mix-base,mix-policy,mix-joint,mix-base-r}.jsonl
```

单独查看前缀策略时，只在原自适应配置上加 `RCPTC_PREFIX_WIDTH=1`。完整组合再叠加 `with_verification_kernels` 中的四项设置。以上示例用于复现开关，分项实测中的不同历史构建和实际顺序见 [runs.json](../../benchmarks/results/20261225-verify/runs.json)。

比较固定七枚草稿时，逐请求核对接受数、提案数、轮数和图重放数。自适应配置可以改变这些计数，但必须逐个匹配最终 ID 和停止原因。用[离线脚本](../../benchmarks/results/20261225-verify/verify.py)可重算发布数据中的计时、调用次数、头部投影工作量和等待区间。原始参考与输出文件用于独立的逐 ID 核对。
