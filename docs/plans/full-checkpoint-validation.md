# 从 BF16 转换并验证 Qwen4-35B-A3B

2026-12-22 · [量化器计划](v0.3-quantizer.md) · [上一轮安装包](../../benchmarks/results/20261222-runtime/installed.md) · [验收线](../../ROADMAP.md#共同验收规则)

本轮要回答两个问题。首先，使用正式安装包，从 33 个 BF16 模型分片直接编码的文件能否在新进程加载并推理。其次，沿用同一配方时，全部重新编码会怎样改变质量、显存和请求恢复行为。先固定现有混合配方，避免同时引入新的 Gate/Up 解码路径。

## 输入与对照

| 标识 | 内容 | 用途 |
|---|---|---|
| A | 正式 IQR-V4 | 产品质量对照 |
| B | 原校准配方、缓存组装的 CPTC4 Down | 对照校准和重新编码引入的变化 |
| C | 本轮从 BF16 全量重新转换的 RAD | 验证端到端交付 |
| BF16 | 原模型的留出集全词表对数概率 | 逐位置 KL、Top-1 一致性和 NLL 参考 |

C 使用 Qwen4-35B-A3B 的源版本 `c06f0c19d9411aba77f8d5948f69ae825c7161cb` 和安装包 `fcaacba`。沿用开发阶段重新采集的 32 × 256 校准输入，种子 3540，保留每层和单专家统计。Gram 可能在低位不同，因此 B 和 C 的差异不能全部归因于编码器。C 的转换不读取 B 的量化平面。

40 个主干块中 10,230 个非保护专家的 Down 使用 CPTC4，Gate/Up 仍使用 MAD。保留原配方的 10 个 BF16 专家和第 40 号草稿块的独立编码。先验证完整模型的生产路径，再单独决定是否扩大 CPTC 覆盖。若程序中断，只允许沿用同一份输入摘要、校准、配方和日志恢复。保存失败证据和已通过的 A、B。

## 可复核的测试顺序

1. 给转换进程分配已核验的空闲卡。保存源文件、校准与程序摘要，记录转换耗时、日志进度、显存采样峰值和主机内存。转换完成后从新进程执行 `inspect --deep --sha256`。核对目录、编码数量、逐张量形状、码本和尺度。核验失败即隔离候选。
2. 以 B 和 C 的逻辑张量名对齐，区分格式、码流、尺度和容器位置变化。只用完整文件哈希判定全文件一致，独立报告各类权重平面的差异。
3. 对照既有 A、B 留出记录，给 C 重新采集相同 32 篇文档的 8,192 个预测位置。TP2、WHT6、BF16 KV、MTP0。强制逐 token 核对输入。按语种和任务分层，以文档为单位配对重采样 5,000 次。KL 使用全词表并还原前 16 项的 FP32 值，Top-1 用排名第一的 ID。
4. 对照 A、B 的五样例 GSM8K 记录，按相同顺序编号和提示摘要，在两组独立 TP2 服务分摊 1,319 题，每个服务一次只处理一个请求，i4r、MTP3、关闭思考、最大输出 2K。保留缺失、截断、退步和新增正确的题号，按题重采样。共享主机上的并行运行只用于质量验证。
5. 对 C 做单卡和双卡服务验证。四路并发，输入含长短提示、慢读、主动断开，检查回收后的队列和 KV，再重放固定请求。记录进程与空闲状态。长窗用真实输入复验。未经同组交叉对照的时间只作为该候选观测值。

正式质量门槛沿用 A 基准，KL 比值的 95% 上界不超过 1.05，Top-1 和 GSM8K 差值的 95% 下界分别不低于 −0.5 和 −1 个百分点。不得把 B 的速度直接移给 C，也不得根据其中一次平均指标改善认定可发布。

### 速度对照补充（计时前登记）

在 C 完成整模加载后，增加独立的 A、C、C、A 四次启动，分别让正式 Radiance 和安装版 RadeonCPTC 读取对应权重。每次启动使用相同服务设置，保留预热和独立重启。短组在一对 R9700 上运行 `short`，各有 16 对 8K 和 128K 样本。另一对卡运行 `windows`，每种窗口均为四对。第一组启动比较中文、代码，第二组启动比较英文、检索。不合并不同卡的结果。两对卡共享主机，记录为本机实测。

主表固定选取短组的 8K 和 128K、`windows` 的近 1M。每一对核对提示摘要、缓存和 MTP 计数。另列 `windows` 全部窗口的输出长度、后缀重复和必需项目遗漏数。命中所有关键词只能说明规则通过。四对长窗不估计置信区间。质量以留出集和 GSM8K 的原定门槛为准。

```bash
for suite in short windows; do
  python3 benchmarks/serve.py "$suite" "$RUN" --stock "$STOCK" --native "$PREFIX" \
    --baseline "$IQR" --candidate "$CANDIDATE"
done
python3 benchmarks/summarize.py "$RUN" --suite short --suite windows > paired.json
python3 benchmarks/acceptance.py paired.json quality.json --long-suite windows --require
```

`quality.json` 的 `difference` 取自留出报告的 `intervals.iqr`，`gsm8k_ci` 取自逐题报告的 `paired.iqr.ci`。最后一条命令在未通过或样本不足时返回非零退出码。

### 续转到终点的独立复验

保留 C 的转换日志副本和输入清单。用 [recovery_fixture.py](../../benchmarks/recovery_fixture.py) 在新的空目录制作故障样本。校验 C 的完整摘要后复制文件，仅在副本内移除最后 600 条完成记录，清空对应数据平面。这样可以同时覆盖主干 CPTC、MAD 和草稿权重。模拟的是尾部写入尚未完成的情形，不覆盖断电导致已确认写入损坏的情况。

```bash
python3 benchmarks/recovery_fixture.py "$CANDIDATE" "$SAVED_JOURNAL" "$NEW_DIRECTORY" \
  --remove 600 --expect "$ORIGINAL_SHA256"
```

使用独立容器，将副本目录挂到原输出目录对应的容器路径。原文件始终只读。保持相同源文件、统计、配方、程序以及容器内输入输出路径，改用单卡加 `--resume`。检查复用记录数、重新计算数、最终深度检查和全文件 SHA-256。如果文件摘要有差异，按逻辑张量继续核验。

### 独立的 Top-1 补充实验

首轮 32 篇文档已得到结果。相对 A，C 的 Top-1 差值为 −0.134 个百分点，95% 区间为 [−0.745, +0.464] 个百分点。保留首轮结果，在查看以下新样本的预测前固定补充设计。原始质量门槛和首轮结果均保持不变。

- 另取 128 篇文档，共 32,768 个目标位置。每篇固定 257 个 token。英文使用原始测试集中跳过前八篇后的英语文本，代码从上游提交 `5a82446fe12c2f2e0b0cd4c9d87d6bc9dbd713c9` 的 core 目录抽取，排除首轮源文件。中文库存记录和算术为新模板生成的样本。四组各 32 篇，抽样种子 20261223。排除与校准及原测试集前 256 个 token 完全重复的序列。模板相关性仍限制外推。
- 固定语料摘要 `4704572a50831bf5b28957bdd8a5d7216e313b0f9b356ee48e72f208b01d2a6e` 和小端 int32 输入摘要 `23e4aedf4d55802b200ca3dec37213a32b037d833f65b82f8b0158c1f56582a4`。在运行评分前核对两份推理记录的文档顺序、实际输入、预测偏移以及 BF16 参考。
- 只比较 A 和 C 与 BF16 第一预测的一致率。继续使用 TP2、WHT6、BF16 KV、MTP0。参考使用原始 BF16 模型、eager 路径和批量 2。按组独立抽取文档，再合并四组计算配对均值差，共重采样 5,000 次。取双侧 95% 区间，差值下界须达到 −0.5 个百分点。分别报告两轮，不能用补充结果覆盖首轮。
- [实现](../../benchmarks/confirm_top1.py)单独保存 BF16 第一预测，避免保存另一套全词表参考。使用同一次冻结生成的目录和校准输入 ID。语料、源文件和模型均在本机。

```bash
python3 benchmarks/confirm_top1.py freeze "$RUN" --checkpoint "$BF16" --test "$TEST_PARQUET" \
  --source "$CLEAN_UPSTREAM" --previous "$PREVIOUS_IDS" --calibration "$CALIBRATION_IDS"
python3 benchmarks/confirm_top1.py reference "$RUN" --checkpoint "$BF16" --prefix "$PREFIX"
python3 benchmarks/teacher.py record "$PREFIX" "$IQR" "$RUN/corpus.jsonl" "$RUN/record-A"
python3 benchmarks/teacher.py record "$PREFIX" "$CANDIDATE" "$RUN/corpus.jsonl" "$RUN/record-C"
python3 benchmarks/confirm_top1.py score "$RUN" --iqr "$RUN/record-A" --candidate "$RUN/record-C"
```
