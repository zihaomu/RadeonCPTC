# Direct 长窗口与八行验证

2026-12-25 · [基准结果、适用范围和限制](../../benchmarks/results/20261225-horizon/README.md) · [上一轮双卡路径](verification-prefix.md)

Qwen4-35B-A3B 使用 MAD Gate/Up、CPTC4 Down、i4r KV 与 BF16 索引。Direct 在 C++ 和 HIP 中执行。Rust/Tokio 仍负责服务调度。下文实验开关都要在创建引擎前设置，默认关闭。无需改写模型、草稿或 KV 格式。

## 如何衡量草稿质量

每条输出的首枚 token 来自 Prefill。之后有两类调用。普通单步返回一枚，推测轮返回被接受的前缀，并在首个分歧处返回目标 token。命中 EOS 时无需补一枚。对于本轮开启 Graph 的测试，每个推测轮重放提案和验证各一次，单步只重放一次。因此

- 实际每次提交量 = 总生成量扣除每条首枚 ÷ (总重放数 − 推测轮数)。**4 枚目标用这个口径**。所有单步、尾部和 EOS 都计入。
- 每个推测轮提交量 = 扣掉首枚和普通单步后的生成量 ÷ 推测轮数。已接受的草稿枚数另列，避免把纠正 token 计成草稿。
- Decode = 所有热请求的生成量扣除每条首枚 ÷ 总 Decode 秒数。包含实际发生的图捕获。日志里的宽度耗时扣除捕获，包含准备、草稿、验证、提交和同步，不能视为某个算子的 GPU 时间。

[选择器](../../src/direct/dflash.hpp)与[请求状态](../../src/direct/engine.hpp)有以下实验。

| 环境变量 | 改动 |
|---|---|
| `RCPTC_DRAFT_CAUSAL=1` | 保持已提交的 2K 环形 KV，限制每个草稿位置只看当前及之前的掩码。对照可见整个草稿块。 |
| `RCPTC_DRAFT_BUDGET=1` | 在可用输出预算内选最大的 8、4、2、1 行，优先于基于置信度的缩短决策。用于区分尾部损耗和提案错误。 |
| `RCPTC_DRAFT_LOOKUP=1` | 只搜索当前请求已确认的最近 8K。找 3–32 枚的最长匹配，等长候选取共同续文，不跨聊天边界。随已有锚点上传至多七个提示。只在前缀持续吻合时给入围词加 1.5 分。 |
| `RCPTC_DRAFT_PATH=1` | 对每一位置的 16 个入围词计算与前一位置的 16 个候选之间的转移，逆向选择预计接受长度最大的单条路径。与 LOOKUP 互斥。 |

路径选择在每个前驱上将带前驱偏置的分数归一化，得到条件概率估计 `p(j|i)`。终点价值为零。逐位置逆推 `V[r,i] = max_j p(j|i) × (1 + V[r+1,j])`，再从锚点正向读取各位置。与单纯取当前最高分相比，略低分但后续确定性更高的路径有机会入选。该概率限于草稿的前 16 个候选，并不代表目标模型的真实分布。路径搜索每轮最多使用 7 KiB 转移表和两个 GPU kernel，目标侧仍只验证一条链。首个不匹配处停止，未接受的 GDN、PLE 与 KV 状态不能推进已提交位置。

## 八行计算和双卡依赖

| 环境变量 | 作用范围 |
|---|---|
| `RCPTC_MOE_VECTOR8=1` | TP2 整专家分卡且非 WMMA 分块，64 条路由。四个 lane 配合求 Gate/Up，一次读 16 字节，INT8 点积后按组缩放，保留 BF16 舍入与 Hadamard，再用向量化 Down。 |
| `RCPTC_MOE_DOWN8=1` | 单独使用八个 lane 协作的向量化 Down，保留原 Gate/Up。保护行和稀疏回传掩码仍有效。VECTOR8 同时启用两段。 |
| `RCPTC_DENSE_QUAD8=1` | GDN、QSA 及满足对齐的 BF16 投影。一个 wave 计算 8 行 × 4 列，保持原累加和归约顺序。 |
| `RCPTC_PLE_PIPELINE=1` | TP2 小行数下，在第 0 层等待副卡前，发出第 1 层仅依赖 token 特征的 PLE key/value 投影。门控、历史及残差仍按依赖执行。 |
| `RCPTC_LOCAL_SPAN=1` 或 `2` | 40 层分五组，每八层的最后一层或两层用主卡本地专家。保留词表合并，每次目标调用的跨卡交汇点由 41 变为 36 或 31。需要整专家分卡及主卡的权重空间。 |

跨层流水目前覆盖可提前执行的 PLE 子图。本地连续层减少图被跨卡事件切开的次数，增加了主卡计算负担。后一层的主干、路由与注意力仍依赖前一层结果。报告的跨卡次数来自引擎逻辑交换计数，每个 512-token Prefill 分块也发出专家请求。计数和载荷不等于 PCIe 硬件计数器或等待时间。

## 长上下文和校验

- [Direct ABI](../../include/radeoncptc/direct.h) 的上下文参数上限为 1 Mi token。最后一页的分配、回收、序列化尺寸及 [QSA](../../src/direct/attention.hpp) 的晚到高分与同分顺序都要单独测。QSA 可能有 262,144 组同分，用 19 位保存相等项计数，高位保存严格大于阈值的数量。旧的低 16 位会进位。
- DFlash2 不分配 MTP 专用的整窗 KV。开启 `RCPTC_ARENA_PREFILL=1` 后，TP1 在权重加载完成后按 256 字节对齐从现有空闲区预留 512 MiB，供 MoE 预填解包使用。空间不足则走原有显存检查。仅适用于未强制 packed 且分块至少 256 的路径。该缓冲区与权重分开记账。
- `RCPTC_AUDIT_GREEDY=1` 要求单槽 DFlash2 且不开启注意力按头切分。保留 Prefill 结果和首枚输出，保存递归与索引尾部状态。生成后恢复状态，用目标模型单步重算后续全部 ID，首个分歧即报错。重算读取同一前缀 KV，按因果位置覆盖后续槽位。额外重算耗时单列。它不能验证共享的 Prefill、首枚或与其他模型的语义一致性。
- 检索题有单独的关闭推测解码对照。扩展题要求先给回执，再写解析器与十个测试，输出预算 128 枚，主要检查持续解码、回执出现和格式。长度截断的代码不计为完整编程任务通过。

## 复现

按[构建说明](direct-optimization.md)准备 Direct、模型、草稿与 tokenizer。下面使用已分配的空闲 GPU，双卡要求双向 P2P。短输入的生成方式与[上轮脚本](verification-prefix.md)一致。从干净环境开始，先准备输入和独立参考。

```bash
export PYTHONPATH="$PWD/python"
python3 benchmarks/direct_horizon.py "$TOKENIZER" "$RUN"
python3 benchmarks/direct_horizon.py "$TOKENIZER" "$RUN" --extended
python3 benchmarks/verification_mix.py "$TOKENIZER" "$RUN/mix.ids"

horizon_case() {
    local tp=$1 name=$2 fixture=$3 cap=$4 count=$5
    shift 5
    rcptc-direct "$MODEL" --tp "$tp" --bf16-index --graph --chunk 512 --context "$cap" \
        --max-new "$count" "$@" <"$RUN/$fixture.ids" >"$RUN/$name.jsonl" 2>"$RUN/$name.log"
}
horizon_case 1 oracle perf 16384 96 --mtp 0
horizon_case 1 oracle128k 128k 131200 128 --mtp 0

export RCPTC_GRAPH_COPY=1 RCPTC_TRACE_WIDTHS=1 RCPTC_WIDE_VERIFY=1
export RCPTC_GDN_REPLAY=1 RCPTC_COMMIT_FUSE=1 RCPTC_HC_JOIN=1
export RCPTC_TP_EXPERTS=1 RCPTC_MOE_FUSE=1 RCPTC_TP_SPARSE_REPLY=1
export RCPTC_ROUTE_FUSE=1 RCPTC_LOCAL_NORM=1 RCPTC_QSA_PROJECT=1
export RCPTC_DRAFT_Q4=1 RCPTC_HEAD_SCREEN=1 RCPTC_LATE_JOIN=1
export RCPTC_VOCAB_STRIPE=1 RCPTC_SCREEN_WMMA=1 RCPTC_SCREEN_REDUCE=1
horizon_draft() {
    horizon_case "$@" --dflash2 "$RUN/draft.bin" --progress
}
horizon_draft 2 fixed perf 16384 96
RCPTC_MOE_DOWN8=1 horizon_draft 2 down perf 16384 96
RCPTC_LOCAL_SPAN=2 horizon_draft 2 span perf 16384 96
RCPTC_DRAFT_PATH=1 RCPTC_DRAFT_BUDGET=1 horizon_draft 2 path perf 16384 96
python3 benchmarks/direct_windows.py "$RUN/oracle.jsonl" "$RUN/"{fixed,down,span,path}.jsonl

export RCPTC_ADAPTIVE=1 RCPTC_PREFIX_WIDTH=1 RCPTC_AUDIT_GREEDY=1
horizon_draft 1 recall 128k 1048576 128
python3 benchmarks/direct_horizon.py "$TOKENIZER" "$RUN" --run recall --reference "$RUN/oracle128k.jsonl"
horizon_draft 1 code128 code-128k 1048576 128
RCPTC_ARENA_PREFILL=1 horizon_draft 1 arena128 code-128k 1048576 128
horizon_draft 1 code1m code-1m 1048576 128
python3 benchmarks/direct_horizon.py "$TOKENIZER" "$RUN" --extended --run code1m
```

如需完全复现单卡连续三条请求的捕获开销，依次拼接 `128k.ids`、`code-128k.ids`、`code-1m.ids` 后在同一进程执行。每行输出对应一个请求。单独启动时首次遇到每种宽度都需捕获。隔离算子测试使用 `RCPTC_BENCH_VERIFY8=1 ./build/direct_gpu_test`，先核对最终激活、缩放和输出，再运行合成数据的交替计时。每对各循环 32 次，十对取中位数。
