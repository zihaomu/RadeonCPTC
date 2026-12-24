# Direct 原生执行优化跟踪

2026-12-24 · Qwen4-35B-A3B · Radeon AI PRO R9700 · [进度页](progress.md) · [基线](../../benchmarks/results/20261224-gdn/README.md)

目标是降低首 token 和每轮验证的耗时，同时保持目标模型质量和会话语义。以 f3315b6 为对照，执行包 9a938bd，CPTC4 Down、MAD Gate/Up、i4r KV、BF16 索引、512 行分块、单槽贪心。以下各项分别记录实现、实测和启用决定。

| 顺序 | 项目 | 主要验收 | 当前阶段 |
|---|---|---|---|
| 1 | P0 专家验证 | 单卡多行 WMMA、复用、保持压缩权重，检查逐 ID 和多槽 | TP1 验证已默认启用，双卡短行 WMMA 和压缩 Down 可选 |
| 2 | P0 稠密 INT8 | GDN、HC、词表分别测试吞吐和输出漂移 | 已实现，逐 ID 对照未通过，默认关闭 |
| 3 | P0 TP2 | GDN、QSA 分头，检查两卡的历史状态与输出 | 已分头，修复门控漂移，独立开关 |
| 4 | P0 HC | 上投影、门控与四路合并融合 | 已启用，省去上投影写回，未证明独立加速 |
| 5 | P1 QSA | 分块 Prefill，减少中间量 | 已启用，限制工作区峰值 |
| 6 | P1 PLE | 驻留与预取，区分加载和运行时缺页 | 已实现，保留 lazy 默认值 |
| 7 | P1 DFlash2 | 原生分块草稿，核对目标输出和实际接受数 | 已接入 CLI 和服务，单槽显式启用 |
| 8 | P2 分段图 | 减少主机提交，检查捕获与重复重放 | 已实现工作卡图内复制，实验开关 |

## 实验口径

- 固定输入覆盖 128、2K、8K，生成 96 枚，每次进程首条预热单列。单卡、双卡和不同推测策略分别记录。
- 正确性套件包含短输出、提前 EOS、重复输入、跨页、多槽。精度变化的实验独立开关并单列错误，不把速度作为默认启用的唯一依据。
- 跨卡和异步操作需验证完成信号、错误传播和缓存生命周期。保留原实现和可复现的启动方式。
- 此前同机 16 条 8K 任务，历史集成版每步约 9.34 ms，独立 Direct 热文件缓存约 26.62 ms，产出分别为 2.64 和 2.72 token。两者配置和输出不同。下文只用 Direct 的同输入运行做本轮配对。

## 实施日志


### 第一轮，计算与内存

- 17f4020 把 TP1 的多行验证与多槽 Decode 接入已有的专家分组与 WMMA 路径。相同专家的行共用一个 16 行 tile，在寄存器内展开 CPTC4 Down，单行保留 GEMV。MTP1、2、3 各 11 个请求、238 枚输出与原提交逐 ID 相同。4 槽 HTTP、SSE 和取消通过，18 个完成，1 个取消，峰值批量 4。
- 84ac5dd 融合 HC 上投影、BF16 舍入、sigmoid 和四路合并，复用多行的权重。每次主干执行省 80 次启动和每行 1.25 MiB 中间写回。TP2 全部 768 枚输出相同。单轮热 Decode 97.06 → 96.88 tok/s，尚无独立提速证据。
- fbbe6de 新增每输出通道权重和每行激活对称 W8A8，INT32 点积，支持 1 到 4 行和分片词表。多行 Prefill 保留 BF16，因此额外占用显存。通过环境变量 RCPTC_INT8 选择 gdn、hc、lm，可用逗号组合。实验模式禁用状态导入导出，避免混合数值路径。
- 545fa7d 将 QSA 的索引评分、选择、softmax、值归约统一分成 128 查询一块，沿用绝对页号和每行因果界限。512 行、16K 容量时，主 scratch 预留从 524 MiB 减至 222 MiB。
- 28b7b13 增加 RCPTC_PLE 的 lazy、prefetch、resident 模式。后两者分别向内核提示文件预读和锁定约 19.07 GiB 主机内存，锁定失败直接报错。CLI 另报运行期进程缺页数。未清空共享主机页缓存。
- f52652b 支持将 TP2 请求和返回复制内核纳入工作卡图。跨卡仍有事件依赖，统计字节数包含图内传输。另设 RCPTC_TP_WMMA 验证双卡短批次的直接 CPTC4 计算。

### 第二轮，独立开关与负结果

以下每次进程使用相同的 8 条输入、每条 96 输出。速度排除首条预热，按总 token 和总微秒汇总，Decode 排除每条首 token。分歧包含预热，以贪心目标 ID、停止原因为准。请求中有重复输入，分歧比例不代表通用模型精度。不同卡可能同时跑其他实验，不把小幅差值解释成确定收益。

| TP1 模式 | 热 Prefill tok/s | 热 Decode tok/s | 分歧请求 | 运行期次缺页 | 加载秒 |
|---|---:|---:|---:|---:|---:|
| BF16、lazy | 1682 | 53.04 | 0/8 | 174454 | 13.03 |
| prefetch | 1657 | 53.78 | 0/8 | 138308 | 12.60 |
| resident | 1656 | 53.07 | 0/8 | 128844 | 20.35 |
| W8A8 GDN | 1698 | 50.74 | 8/8 | — | 13.05 |
| W8A8 HC | 1693 | 48.39 | 8/8 | — | 12.21 |
| W8A8 LM Head | 1687 | 55.81 | 6/8 | — | 12.47 |
| 三组 W8A8 | 1680 | 54.01 | 8/8 | — | 13.30 |

三组 PLE 运行期主缺页均为零。保留懒加载，预读和驻留只在需要时显式请求。锁页需要足够的 memlock 额度。INT8 的 GDN 只量化 inz 和 out，HC 只量化 down/up。门控、卷积和归一化保留现有精度。输出序列变动也改变 MTP 接受率，表中数字不等同于独立矩阵乘的收益。

- 双卡首次直接解码 Down 时出现 HIP 访存错误。原加载器只保留展开后的缓存，直接计算需要持久的压缩块和查找表。6029e76 将两种存储分开，按实际存在的权重分派，并检查指针。RCPTC_TP_WMMA=1 只切换短批验证，RCPTC_TP_PACKED=1 让两卡的 Down 都保留 CPTC4、即时解码。
- 首次双卡分头达到约 3.86K Prefill，但 8 条都出现分歧，停止作为候选默认值，转为逐层比对。首次 DFlash2 实验有 4 条分歧，继续检查每个回滚点。

### 第三轮，定位分歧

**双卡 GDN 和 QSA**。在同一进程中插入未切分的对照计算，逐层保存 BF16 输出。128 行 Prefill 加 3 次单行 Decode，10 个 QSA 层全相同，30 个 GDN 层中有 11 个在 Prefill 出现差异。继续跟踪第 10 个 GDN 层，输入投影、QK、V 和衰减相同。门控矩阵第 62 行第 38 列出现 49117 与 49118 两个 BF16 位型，导致 223 个归一化值不同。d53af22 保持两卡门控 GEMM 都是 64 行，每卡取对应的 16 对门控。此后 8 个请求、768 枚输出全部相同。

分头模式中，GDN 每卡做半数输入投影、卷积、16 个状态头和门控归一化。QSA 每卡做 8 个查询头、1 个 KV 头的打分、softmax 和值归约。工作卡只接收新增的第二个 i4r KV 头、本轮查询、门控与选择结果。主卡保留 QSA 投影和索引选择、两种输出投影、共享分支及完整 KV 页。此实现兼顾现有存档格式，仍保留主卡原始 GDN 权重和工作卡的额外页空间。TP2 没有覆盖每个算子。

**DFlash2**。f8a12aa 从本地 BF16 权重载入五层草稿模型，在目标层 19、23、27、31、35 的下一层 HC 混合后取特征。已提交的目标特征进入 2K 环形缓存，锚点和 7 个掩码占独立位置。用全词表前 16 候选和前驱、后继码本选出 7 枚草稿，主干并行验证 8 行，只提交匹配前缀与首枚纠正或奖励 token。末尾剩余不足 8 个输出时改为普通解码。

首次分歧只出现在超过 QSA 稀疏阈值的 2K、8K 输入。旧的 8 项索引尾部在 8 行试算后无法保证保留前一个未完成分组的原始键。1785293 将该模式的尾部扩大到 16 项，并补齐 8 行融合投影。单卡与双卡的 768 枚输出现在均与 TP1 关闭推测的贪心参考一致。短任务另测无图模式，11 个请求 238 枚输出相同。未验证草稿 logits 与外部框架逐值相同。

1f6ff00 将 DFlash2 接入 Rust 服务。旧 ABI 仍使用 4 枚 ID 的结构体。新入口 `rc_direct_open_dflash2` 和 `rc_direct_step8` 用于最多 8 枚 ID 的单轮输出，普通请求仍支持原动态库。

## 复现方式

在已安装 Direct 的环境中，从仓库根目录运行。设置 MODEL 为匹配的 CPTC4 Down RAD、TOKENIZER 为对应 tokenizer.json，DF_DIR 为本地 Qwen4-35B-A3B DFlash2 BF16 目录。两张卡需支持双向 P2P，示例使用已分配的逻辑设备。

```bash
export PYTHONPATH="$PWD/python"
RUN=$(mktemp -d)
python3 benchmarks/direct_decode.py prepare "$TOKENIZER" "$RUN/perf.ids"
python3 tools/pack_dflash2.py "$DF_DIR" "$RUN/draft.bin"

run_direct_case() {
    local name=$1
    shift
    rcptc-direct "$MODEL" --bf16-index --context 16384 --chunk 512 --graph \
        --max-new 96 "$@" <"$RUN/perf.ids" >"$RUN/$name.jsonl" 2>"$RUN/$name.log"
}
run_direct_case oracle --tp 1 --mtp 0
run_direct_case single --tp 1 --mtp 3
run_direct_case dual --tp 2 --mtp 3
RCPTC_TP_HEADS=1 run_direct_case heads --tp 2 --mtp 3
RCPTC_GRAPH_COPY=1 run_direct_case copies --tp 2 --mtp 3
RCPTC_GRAPH_COPY=1 RCPTC_TP_HEADS=1 run_direct_case both --tp 2 --mtp 3
RCPTC_GRAPH_COPY=1 run_direct_case flash --tp 2 --dflash2 "$RUN/draft.bin"
python3 benchmarks/direct_experiments.py "$RUN/perf.ids" \
    "$RUN"/{oracle,single,dual,heads,copies,both,flash}.jsonl

RCPTC_INT8=gdn,hc,lm run_direct_case quant --tp 1 --mtp 3
python3 benchmarks/direct_experiments.py --allow-drift \
    "$RUN/perf.ids" "$RUN"/{oracle,quant}.jsonl
```

服务启动示例。部署同一套构建产物的 Rust 可执行文件、C++ 库和 HIP 库。草稿包约 754 MiB，按指定的 81 个张量顺序存储。转换器检查形状和配置，不会覆盖已有文件。

```bash
rcptc-service --model "$MODEL" --tokenizer "$TOKENIZER" --tp 2 --slots 1 \
  --context 16384 --chunk 512 --graph --bf16-index --dflash2 "$RUN/draft.bin" \
  --listen 127.0.0.1:8140
```

- DFlash2 与 MTP、会话快照互斥。只接受单槽、chunk 至少 8。TP2 草稿位于主卡，额外复制完整 BF16 词表供全局 top-16 使用。
- 分头与 INT8 GDN 互斥。其余环境变量在打开引擎时读取。图内复制仅在 TP2 且开启图时有作用，跨卡等待仍由事件完成。
- 评测脚本按每条请求逐 ID 比较，出现分歧默认返回失败。仅对明确研究数值变化的实验使用 --allow-drift。
