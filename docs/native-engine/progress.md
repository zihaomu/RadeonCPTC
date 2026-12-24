# RadeonCPTC 独立引擎进度跟踪

[九项任务](#九项任务) · [验收清单](#验收清单) · [真机基线](#真机基线) · [进展记录](#进展记录) · [八阶段计划](README.md) · [构建与复现](run.md)

**本轮跟踪**　[Direct 八项原生优化](direct-optimization.md)

**2026-12-24 · [GDN、MoE 和 TP2 分段图](../../benchmarks/results/20261224-gdn/README.md)**　单 R9700、MTP0，14 对热请求的 Decode 配对中位数提升 3.0%，13 对变快。8K 为 44.44 → 45.87 tok/s。双卡实测尚缺，以下一轮真机对照决定是否启用分段图。

- [x] P0 · 融合 GDN 卷积、历史及扫描输入，在短序列合并输入和门控投影。单卡 MTP0–3 对照通过。
- [x] P0 · Gate/Up 只发一份输入，Down 等待移到共享专家计算之后。单行每层专家收发按布局减少 35.1%。
- [x] P1 · 实现双卡按通信边界分段的 HIP Graph，保留显式事件与拷贝，默认关闭。
- [ ] 在两张空闲 R9700 上运行[三版本对照](../../benchmarks/direct_tp2.py)，核对输出、实际收发、捕获成本和稳态速度。另测跨卡等待、异常退出及多槽回退。

**2026-12-24 · [Direct 内核与服务复测](../../benchmarks/results/20261224-decode/README.md)**　双卡贪心 Decode 的配对中位数提升 7.3%，28 对中 24 对变快。8K 单槽 MTP3 固定 96 token 的热请求 Decode 中位数为 88.88 tok/s。另一次 128K 代码题首 token 用时 47.16 秒，HTTP 标准模板首段为 47.22 秒。长输入各一次。

- [x] 固定输出与逐条校验，完成 ABBA 和 BAAB 双卡对照。关闭推测的 5% 本机目标通过。
- [x] 融合 1–4 行 HC 投影与激活，复用 i4r K/V 和 QSA 索引键，按词表分片归约候选。单卡与双卡各测 MTP0–3。
- [x] 核对长输入、真实流式内容、取消、分支与回滚。三条提前选 KV 的探索仍保留在[原计划](kv-lookahead.md)中。
- [ ] 下一步分解 GDN、路由专家、跨流等待，测 128K 多组逆序对照和混合流量长尾。双卡分段图的后续进度见页首，多槽 MTP 和 DFlash2 仍未接入。

**2026-12-24 · [独立服务](service.md)**　Rust 已接入 C++ Direct，支持多槽连续批处理、HTTP/SSE、快照和分支。TP2 多槽与单槽推测分开验证。[里程碑](rust-control-plane.md#实施顺序) · [测试证据与限制](../../benchmarks/results/20261224-service/README.md)。旧版九项任务的计数不变。

**2026-12-24 · [主线计划与架构图](rust-control-plane.md)**　确定 Rust + Tokio 管理服务、调度和分层存储，C++ Direct 管理逐轮执行与物理资源，HIP 负责计算。[首批任务](rust-control-plane.md#首批提交)先固定 CLI 对照，拆出共用执行器与 C ABI。下方旧原型的完成数不计入新服务验收。

**2026-12-24 · [Direct 原生 Prefill、TP2 和 MTP](../../benchmarks/results/20261224-direct-parallel/README.md)**　执行器已接入有效专家分块、TP1 临时展开、双卡路由专家与词表投影分片，以及一至三个草稿的验证和回滚。单卡和双卡各四组模式在 11 条短请求上全部逐 ID 对齐。8K 和 128K 的结果以报告中的实际配置为准。

双卡仍以 GPU 0 承担注意力和递归计算。多槽和 MTP 不能同时启用，TP2 暂用显式流。执行层继续跟踪长输入的 QSA 成本、注意力分片和基于实际接受率的草稿深度选择。旧版的 HTTP、持久化和跨后端一致性门槛继续独立跟踪。

**2026-12-24 · [Direct](direct.md)**　新增独立 C++ / HIP 执行器，覆盖 40 层 Qwen4、分页 i4r、槽位隔离、整步图重放和设备端贪心采样。新版本开关图及双槽交错的 11 条响应逐 ID 和停止原因一致。ATen 对照与 Direct 在两个不同长度的代码输入上发生分歧。单卡 128 token 短输入 16.20 → 43.96 tok/s，8K 代码题两次为 36.27 和 42.24 tok/s。最终安装版的 128K 加法题为 701.34 tok/s Prefill、40.77 tok/s Decode，函数通过 AST 检查，回答达到 192 token 上限。[数据和复测方法](../../benchmarks/results/20261224-direct/README.md)

此处首版记录先于 Direct 的多卡和 MTP 实现。本页原有 2 / 9 项验收记录属于前一版本。下一轮应先检查分歧前的层输出、路由和 QSA 选块，然后对长输入的 Prefill 分算子计时。

**2026-12-23 更新** · **2 / 9 项通过本页验收** · [长输入质量与通信复测](../../benchmarks/results/20261223-native-focus/README.md) · [首轮 QSA 与双卡结果](../../benchmarks/results/20261223-native-triad/README.md) · [前一轮记录](../../benchmarks/results/20261223-native-progress/README.md)

本阶段的目标是让独立引擎接管 Qwen4 的执行、调度、状态管理和对外服务。当前独立原型已能运行完整 40 层并恢复 128K 会话，本机实验服务已接入 C++ 批执行，生产接口与安装包仍待验收。

**本次进展**　增加正式 IQR-V4 与同一 CPTC4 权重的外部执行对照，原始 128K 提示两组均给出函数。原数值路径在第 148 步停止，未给出函数。保持输入 ID 和 192 步预算，开启 `--bf16-index` 后第 46 步出现加法函数。该选项只改变索引操作数的舍入，不改变 i4r KV 与默认数值路径。标准非思考模板补足同长度背景，输出预算增加到 384 时，第 210 步首次出现可解析的加法函数，第 383 步正常结束。纯文本系统消息对这个长样本无效。数值一致性、任务判定与停止原因分别记录。

**上一轮结果**　固定 QSA 选块归约和分头矩阵乘法形状后，8K 与 128K 在两次独立 TP1、一次 TP2 参考运行及 C++ 单卡、双卡运行中，32 步完整 logits 摘要、ID 和停止原因全部对齐。128K 输入时，原生双卡 Prefill 为 880.03 tok/s，单卡为 595.36 tok/s。Decode 分别为 12.84 和 14.52 tok/s。该结论限本次固定输入、i4r、2K 分块、贪心、关闭推测的独立引擎。

**保留的失败样本**　同一 128K 加法函数请求延长到 192 枚上限，两个 C++ 配置的 148 步完整 logits、ID 和 EOS 相同，但均只生成了模拟工具操作，没给出函数。01 只验收固定样本的数值一致性。TP1 仍默认使用旧路径，原生 TP2 限实验。[长回答记录](../../benchmarks/results/20261223-native-triad/continuation.json)

**下一步**　用更多独立问题区分模板、预算和选块精度的影响。分开测跨卡等待和 GPU 运算，减少逐步扩展 KV 时的复制。进一步检查分页图切换、双卡故障恢复和近 1M 窗口。

## 九项任务

本页按交付优先级跟踪九项工作。原[八阶段计划](README.md)继续按 32 个细项验收，建表时已勾选 13 项。两套计数分开维护。部分验证的条目仍有验收项待完成。

| 编号 | 优先级 | 工作 | 当前状态 | 已有结果与下一步 |
|---|---|---|---|---|
| 01 | P0 | TP1、TP2 数值一致性 | 已通过（固定回归样本） | 五次独立运行逐步核对完整 logits。三次参考运行另核对 8K 的 160 组和 128K 的 2,560 组逐层摘要。保留旧路径失败样本。 |
| 02 | P0 | 完整性能分析 | 已测算子组 | 已记录单卡、双卡主机与设备流时间线，以及 8K 混批的调度开销。补充低扰动的底层内核和服务排队测量。 |
| 03 | P0 | C++ 原生 Executor | 已通过（TP1 贪心） | C++ 直接加载 RAD，执行 40 层 Prefill、Decode、贪心与停止。持久实例可复用图。TP2 命令行和批接口纳入 06。 |
| 04 | P0 | HIP Graph | 部分验证 | 单卡 35 个 MoE、10 个 QSA 准备和 30 个完整 GDN 子图。双卡 10 个 QSA 准备和 30 个 GDN 前段子图。已核对混合历史、不同长度和 8K 命令行复用，动态选块、分页与跨卡通信留在图外。 |
| 05 | P1 | QSA、GDN、PLE 内核融合 | 部分验证 | 单卡融合与图重放组合通过 128K 全序列对照和 2K 边界的混批状态检查。继续量化每个算子的收益和显存。 |
| 06 | P1 | 完整 TP2 | 部分验证 | 逐层合并小消息使单步逻辑拷贝由 440 次降到 240 次。结合图重放，短输入由 12.49 提高到 16.02 tok/s，单卡为 16.16。稠密投影等仍在首卡，设备失效、超时和近 1M 待验收。 |
| 07 | P1 | 异步存储与资源管理 | 部分验证 | 128K 异步读已接入调度器，在另一请求运行时读取，恢复 8 枚与对照一致。下一步测冷盘、并发、设备传输和 P99。 |
| 08 | P2 | 原生连续批处理和服务 | 部分验证 | C++ 混批已验证 8K 中途加入和 6K 复用。两条并发请求和重复前缀通过短测，模拟执行器已验证 TCP 重置回收，待测 GPU 断连和持续压力。 |
| 09 | P2 | MTP 与 DFlash2 | 部分验证 | 修复短块 PLE 数值差异。DFlash2 直链、双路径和 MTP3 在两组输入上逐 token 对齐，耗时均高于普通执行。继续压缩验证和回滚成本。 |

**暂缓范围**　[残差外推、逐层线性预测头、动态提前量](kv-lookahead.md#暂缓的研究方向)继续保持 Blocked，等待明确恢复。任务 07 可以独立推进精确按需读、异步搬运和资源回收。现有跨层预测默认关闭。

## 验收清单

### P0 · 数值与执行效率

- [x] **01 · 数值一致性**　固定权重、输入、i4r 和贪心解码，关闭推测并使用无损通信。复测 128K 失败样本，记录修复前后逐层差异、输出 token 与停止原因。相同路径重复运行的确定性对照须一致，跨 TP 差异按实验前声明的容差判定。[双卡对照](../../benchmarks/native_tp.py) · [重复 Prefill](../../benchmarks/native_repeat.py) · [五组一致性结果](../../benchmarks/results/20261223-native-triad/parity.json)
- [ ] **02 · 性能分析**　提交 TP1 和 TP2 的逐算子时间表、主机与 GPU 时间线及无跟踪对照。报告调用次数、耗时、重叠区间、未归因时间和主要瓶颈，避免重复累计并行操作。[测量规则](../../ROADMAP.md#共同验收规则)
- [x] **03 · C++ Executor**　独立构建后由 C++ 执行加载、Prefill、Decode、采样和停止。验证逐 token 热路径无需 Python 调度，保留现有参考实现核对输出、游标和状态恢复。[执行器计划](phase-02-qwen4-executor.md) · [独立程序与恢复复测](../../benchmarks/results/20261223-native-progress/standalone.json)
- [ ] **04 · HIP Graph**　对比相同输入下的直接执行与图重放。覆盖输入和专家路由变化、跨页、形状变化与回退，核对输出和状态。分别报告捕获成本、每步提交次数及稳态延迟。[原生内核计划](phase-01-native-kernels.md)

### P1 · 算子、多卡与存储

- [ ] **05 · 内核融合**　分别核对 QSA 选块、GDN 递归、PLE 历史及其输出。保留融合前后的算子与整模对照，按 Prefill 和 Decode 报告收益、额外显存和回退条件。[算子范围](phase-01-native-kernels.md)
- [ ] **06 · 完整 TP2**　验证分片重组、双卡共同提交、超时和单端失败恢复。用相同请求和策略对照 TP1，分别记录 8K、128K 和近 1M 的可运行范围、各卡峰值及吞吐，标明重复测量中双卡确有加速的范围。[TP2 验收](phase-07-native-tp2.md)
- [ ] **07 · 异步存储**　分开测冷盘与热文件缓存。对照同步按需读，报告读取字节、队列峰值、等待时间和 P99 输出间隔。验证取消、慢盘、写满和迟到回调后无错误回填，128K 恢复与分支回滚仍一致。[三级存储](phase-05-tiered-memory.md) · [持久化](phase-04-persistent-inference.md)

### P2 · 独立服务与推测解码

- [ ] **08 · 连续批处理和服务**　在干净环境构建并运行独立 CLI 和 HTTP 服务，核查运行时依赖。混合长短请求，验证中途加入、流式输出、断连、取消、前缀隔离和分支回滚，记录长时间运行的吞吐、尾延迟和回收情况。[调度](phase-03-scheduler.md) · [分支](phase-06-agent-fork.md) · [交付要求](../plans/v1.0-production.md)
- [ ] **09 · MTP 与 DFlash2**　分别对照关闭推测、固定 MTP 深度、DFlash2 直链和树形验证。在相同数学路径下核对贪心输出、拒绝回滚、EOS 与跨页状态。记录每轮接受数、验证与回滚成本、端到端时间，标明可稳定获益的负载范围。[推测策略](phase-08-adaptive-inference.md)

## 真机基线

**2026-12-23 原生单步复测**　同一 128 枚输入，生成 16 枚，首枚计入 Prefill。关闭逐步 logits 跟踪，四轮交替测量后取 15 步平均延迟的中位数。单卡已有 MoE 图。所有配置使用融合与固定顺序 QSA。[完整数据与长输入](../../benchmarks/results/20261223-native-focus/README.md)

| 单卡或双卡 | 原有配置 | 只合并传输 | 只加 QSA 与 GDN 图 | 图加合并 |
|---|---:|---:|---:|---:|
| TP1 | 14.58 tok/s | 不适用 | 16.16 tok/s | 不适用 |
| TP2 | 12.49 tok/s | 13.06 tok/s | 15.15 tok/s | 16.02 tok/s |

以下保留上一轮未合并传输的独立测量。两轮输入和输出长度不同。另做的 128K 标准模板控制中，单卡和双卡生成了完全相同的 383 枚 ID 并正常结束。单卡 Prefill、Decode 分别为 591.89 和 14.32 tok/s，双卡分别为 860.73 和 14.36 tok/s。

**2026-12-23 原生 C++ 复测**　单卡启用融合和 Graph，双卡启用融合与 peer，均从空会话执行。首枚计入 Prefill，Decode 计后续 31 枚。每个长度各一轮，峰值为 PyTorch 已分配显存。[原始数据、复测和限制](../../benchmarks/results/20261223-native-triad/README.md)

| 输入 | 配置 | Prefill | Decode | 首枚 | 生成总时长 | 各卡峰值 |
|---|---|---:|---:|---:|---:|---:|
| 8K | TP1 | 664.98 tok/s | 15.00 tok/s | 12.32 s | 14.39 s | 21.27 GiB |
| 8K | TP2 | 982.44 tok/s | 12.92 tok/s | 8.34 s | 10.74 s | 13.69 / 8.23 GiB |
| 128K | TP1 | 595.36 tok/s | 14.52 tok/s | 220.16 s | 222.30 s | 21.94 GiB |
| 128K | TP2 | 880.03 tok/s | 12.84 tok/s | 148.94 s | 151.36 s | 14.06 / 8.53 GiB |

### 初始对照

建表时的[独立引擎实测](../../benchmarks/results/20261223-native-engine/README.md)使用 Qwen4-35B-A3B、Radeon AI PRO R9700、128K 输入、Batch 1、CPTC4 Down、MAD Gate/Up、i4r KV、贪心、关闭推测。以下是单轮功能实验，最多生成 32 枚 token。后续复测保留这组历史数据，另加日期和报告链接。

| 配置 | Prefill | Decode | 各卡峰值显存 |
|---|---:|---:|---:|
| TP1 | 582.34 tok/s | 10.38 tok/s | 22.45 GiB |
| TP2 | 551.02 tok/s | 8.84 tok/s | 14.88 / 7.87 GiB |

- **状态恢复**　模型就绪后，读取同一保存点用时 0.73 秒。重启前后 32 枚输出一致，历史重算为零。三分支各生成 8 枚后，共享使会话状态张量占用减少 61.38%，不含权重和临时工作区。
- **分页读取**　[8 步预读对照](kv-lookahead.md#分页验证)最后一轮中，按需读取耗时 4.155 秒，提前两层预读耗时 4.242 秒。文件缓存已预热，冷盘表现待测。
- **外部对照**　[集成开发版成绩](../../benchmarks/results/20261223-tp1/README.md)使用 MTP3 与不同的测试负载。两组数据分开记录，后续在同配置、同输入下比较速度。

## 进展记录

每次关键提交后，更新页首日期、当前结论、下一步和对应任务状态，并在下表顶部追加一行。验收通过时勾选对应条目，附上可复现的提交或报告。未通过的实验保留失败样本及影响范围。只有文档更新时注明未做新实测。

| 日期 | 涉及任务 | 变化与结论 | 证据 |
|---|---|---|---|
| 2026-12-24 | 01、02、04、05、06、09 | GDN 两步融合、紧凑专家输入与分段图。完成 TP1 计时，待验证跨卡收益 | [GDN 输入](https://github.com/zihaomu/RadeonCPTC/commit/7c48f9e) · [MoE](https://github.com/zihaomu/RadeonCPTC/commit/9b9272e) · [门控投影](https://github.com/zihaomu/RadeonCPTC/commit/1e482e3) · [分段图](https://github.com/zihaomu/RadeonCPTC/commit/9a938bd) · [对照工具](https://github.com/zihaomu/RadeonCPTC/commit/fe0098a) · [结果](../../benchmarks/results/20261224-gdn/README.md) |
| 2026-12-24 | 01、02、05、06、09 | HC 融合、i4r 与索引复用、词表归约、双向配对及 SSE 检验 | [固定输入](https://github.com/zihaomu/RadeonCPTC/commit/00d3261) · [HC、KV 与词表](https://github.com/zihaomu/RadeonCPTC/commit/36d5725) · [索引复用](https://github.com/zihaomu/RadeonCPTC/commit/6bc531e) · [流式检查](https://github.com/zihaomu/RadeonCPTC/commit/7a72f5c) · [反序复测](https://github.com/zihaomu/RadeonCPTC/commit/43b0c22) · [结果](../../benchmarks/results/20261224-decode/README.md) |
| 2026-12-24 | 03、06、07、08 | 分块边界回归、取消与安装包实测 | [分块修复](https://github.com/zihaomu/RadeonCPTC/commit/bf32d56) · [取消与跟踪](https://github.com/zihaomu/RadeonCPTC/commit/3979e5d) · [恢复测量](https://github.com/zihaomu/RadeonCPTC/commit/4f4c8e6) · [在线聊天](https://github.com/zihaomu/RadeonCPTC/commit/d657cc9) · [测试报告](../../benchmarks/results/20261224-service/README.md) |
| 2026-12-24 | 03、08 | 共用执行器、Rust 驱动与流式连续批处理 | [M1](https://github.com/zihaomu/RadeonCPTC/commit/d92530f) · [M2](https://github.com/zihaomu/RadeonCPTC/commit/ac7b565) · [M3](https://github.com/zihaomu/RadeonCPTC/commit/eecfb7a) · [M4](https://github.com/zihaomu/RadeonCPTC/commit/d76658c) |
| 2026-12-24 | 06–09 | 持久化、分支、双卡错误隔离和独立安装 | [M5](https://github.com/zihaomu/RadeonCPTC/commit/451b5d6) · [M6](https://github.com/zihaomu/RadeonCPTC/commit/9fa3ff3) · [M7](https://github.com/zihaomu/RadeonCPTC/commit/a642190) · [M8](https://github.com/zihaomu/RadeonCPTC/commit/9a500d1) |
| 2026-12-24 | 03、06–09 | 确定 Rust 服务与 Direct 的分工、迁移顺序和验收方法。仅更新文档，未做新实测。 | [实施计划](rust-control-plane.md) · [Direct 基线](../../benchmarks/results/20261224-direct-parallel/README.md) |
| 2026-12-23 | 01、03–06 | 增加外部权重及同权重运行时对照，拆分模板与生成上限。双卡合并传输，新增 QSA、GDN 图。 | [任务表现、计时与边界](../../benchmarks/results/20261223-native-focus/README.md) |
| 2026-12-23 | 01、06 | 延长到自然停止，单卡、双卡 148 步相同。两者均未完成加法函数任务，保留失败样本。 | [逐步记录](../../benchmarks/results/20261223-native-triad/continuation.json) |
| 2026-12-23 | 01、03–06 | 新增固定累加顺序、原生 C++ 图重放与 QSA、GDN 双卡分片。8K 和 128K 回归通过，双卡加速集中在 Prefill。 | [内核](https://github.com/zihaomu/RadeonCPTC/commit/258073d) · [执行器](https://github.com/zihaomu/RadeonCPTC/commit/f9ffce8) · [实测报告](../../benchmarks/results/20261223-native-triad/README.md) |
| 2026-12-23 | 02、08 | 记录长短请求混批的计划、批执行和提交时间，补充各任务构建命令。 | [混批测量](../../benchmarks/results/20261223-native-progress/schedule.json) · [运行步骤](run.md) |
| 2026-12-23 | 03、04、05 | 安装后的 C++ CLI 通过 4 条 ID 和停止原因对照，补充 128K 保存点复测。范围为 TP1、i4r、贪心，HTTP 调度仍使用 Python。 | [执行记录](../../benchmarks/results/20261223-native-progress/standalone.json) |
| 2026-12-23 | 01、06 | 增加确定性选项和 8K 前缀对照。128K 输出相同，8K 仍有 1 枚不同。 | [补充对照](../../benchmarks/results/20261223-native-progress/determinism.json) |
| 2026-12-23 | 07、08 | 在另一请求运行时异步恢复 128K 游标。补充调度器容量、取消和 TCP 断连测试。 | [恢复和服务](../../benchmarks/results/20261223-native-progress/admission.json) |
| 2026-12-23 | 01、06 | 记录 128K 跨卡分歧和双卡调度对照，保留默认布局。 | [一致性](../../benchmarks/results/20261223-native-progress/parity.json) · [通信](../../benchmarks/results/20261223-native-progress/overlap.json) |
| 2026-12-23 | 09 | 两组各 16 枚输出通过贪心对照，保留此前 2,112 token 失败记录。 | [推测记录](../../benchmarks/results/20261223-native-progress/draft.json) |
| 2026-12-23 | 03–05、08 | C++ 生成、流式 HTTP 与 128K 恢复对照通过短测。 | [执行记录](../../benchmarks/results/20261223-native-progress/executor.json) |
| 2026-12-23 | 01、02、04–06 | 提交分片对照、双卡时间线、单卡 HIP Graph 和融合实验。 | [分片](../../benchmarks/results/20261223-native-progress/shards.json) · [单卡回放](../../benchmarks/results/20261223-native-progress/accel.json) |
| 2026-12-23 | 07 | CPU 读写队列完成 128K 状态往返，快照内容 ID 一致。修复取消后仍在执行的写任务提前释放配额的问题。 | [存储记录](../../benchmarks/results/20261223-native-progress/storage.json) |
| 2026-12-23 | 01–09 | 建立本阶段跟踪页，沿用已有真机数据。本次仅更新文档。 | [八阶段报告](../../benchmarks/results/20261223-native-engine/README.md) |
| 2026-12-23 | 07 | 暂缓三项索引预测研究，保留已有接口和实验数据。 | [df2dc90](https://github.com/zihaomu/RadeonCPTC/commit/df2dc90296eccd845a0d6c45bc7ea214cff5b185) |
| 2026-12-23 | 07 | 提前两层的组召回率为 63.95%，分页预读暂未显示稳定加速。 | [6af8ca0](https://github.com/zihaomu/RadeonCPTC/commit/6af8ca03d833fab92a7d42eb2e8992b72ab43e20) |
