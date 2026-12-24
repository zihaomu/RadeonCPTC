# RadeonCPTC 开发路线图

**当前版本为 1.0.0-dev。** [独立引擎设计](docs/native-runtime.md) · [安装与快速开始](docs/runtime.md) · [单卡与双卡实测](benchmarks/results/20261223-tp1/README.md) · [开发记录](CHANGELOG.md)

**主线决策 · 2026-12-24**　采用 [Rust + Tokio 控制层、C++ Direct 执行层、HIP 计算层](docs/native-engine/rust-control-plane.md)。先把已运行的 Direct CLI 拆出可调用的库和 C ABI，再接入 Rust 请求调度、流式服务、会话恢复与 GPU、RAM、NVMe 三级存储。首批开发任务见[提交清单](docs/native-engine/rust-control-plane.md#首批提交)。

现有集成开发版在 Radeon AI PRO R9700（gfx1201）上运行 Qwen4-35B-A3B，构建时引入 Radiance 核心。[Direct CLI](docs/native-engine/direct.md) 已能独立运行。[Rust 服务](docs/native-engine/service.md)是新部署的主线入口，集成版命令保持兼容。进展见[服务实测](benchmarks/results/20261224-service/README.md)。

## 独立引擎实施顺序

[主线里程碑 M1–M8](docs/native-engine/rust-control-plane.md#实施顺序)决定后续开发顺序。下表保留原 Phase 1–8 的能力定义和验收条件，旧原型的通过项在新服务上单独复测。

[独立引擎进度跟踪](docs/native-engine/progress.md)按 P0、P1、P2 列出九项工作、验收条件、当前问题和最近提交。

[八阶段实施计划](docs/native-engine/README.md)列出共用接口、任务编号和验收方法。[独立原型](docs/native-engine/run.md)已在单张 32 GiB R9700 上完成 128K 进程重启和三分支独立对照。下表是各阶段的目标，具体完成度见[实验报告](benchmarks/results/20261223-native-engine/README.md)。

| 阶段 | 交付物 | 在新引擎上验证的结果 |
|---|---|---|
| [Phase 1](docs/native-engine/phase-01-native-kernels.md) | 独立原生内核库 | 无需 Radiance 即可构建并运行 HIP 路由、投影及混合注意力块 |
| [Phase 2](docs/native-engine/phase-02-qwen4-executor.md) | 独立 Qwen4 Executor | 一张卡完成分词、Prefill、Decode、采样和停止 |
| [Phase 3](docs/native-engine/phase-03-scheduler.md) | 自研调度器 | 连续批处理、取消、回收和共享前缀可一起工作 |
| [Phase 4](docs/native-engine/phase-04-persistent-inference.md) | 持久化推理状态 | 128K 会话跨进程恢复后逐 token 一致，完整快照命中时历史重算为零 |
| [Phase 5](docs/native-engine/phase-05-tiered-memory.md) | 三级存储管理 | 压力下按预算在显存、主存和 NVMe 间自动迁移并正确回读 |
| [Phase 6](docs/native-engine/phase-06-agent-fork.md) | Agent 分支 | 三个 Agent 共享前缀，写入、回滚、取消彼此隔离 |
| [Phase 7](docs/native-engine/phase-07-native-tp2.md) | 原生 TP2 | 两卡分片、通信和提交一致，故障时无单边推进 |
| [Phase 8](docs/native-engine/phase-08-adaptive-inference.md) | 动态量化与推测解码 | 在质量和资源约束下选择已验证配方及草稿策略，保留固定对照 |

**权重保持实验状态。** Phase 2、8 同步推进模型导入、独立量化与转换工具，分别验证无损重排和新配方的质量。CLI、HTTP、安装包及干净主机验证沿用[交付检查](docs/plans/v1.0-production.md#实施任务)。模型定版与分发另行决定。

## 现有开发版与历史验证计划

以下计划保留已有结果、测试方法和待查问题。表内版本号用于组织历史工作。集成版通过的项目需在相应独立模块上复测。

| 阶段 | 版本与实施计划 | 首要交付物 | 开始条件 | 状态 |
|---|---|---|---|---|
| 一 | [v0.2 完整原生 MoE](docs/plans/v0.2-native-moe.md) | Gate/Up、激活、Down、路由及专家归并的整层对照 | 现有 Down 内核与托管基线 | 独立算子已验证，整模保留 MAD Gate/Up |
| 二 | [v0.3 量化器](docs/plans/v0.3-quantizer.md) | 从 BF16 生成、检查和重载整模文件 | 已知投影布局，可先实现容器 | [集成版全量重编码和重载通过](benchmarks/results/20261222-full/conversion.md) |
| 三 | [v0.4 单卡推理](docs/plans/v0.4-inference-engine.md) | 无需外部宿主进程的 TP1 文本生成 | 可读取的整模样本和单层参考 | 集成版 TP1 生成通过，逐层定位待补 |
| 四 | [v0.5 多卡推理](docs/plans/v0.5-multi-gpu.md) | TP2 分片、通信、内存规划和故障处理 | 可逐层对照的 TP1 路径 | TP2 已运行至近 1M，未测极限 |
| 四 | [v0.6 MTP 推测解码](docs/plans/v0.6-mtp.md) | 草稿生成、并行验证、状态回滚 | TP2 非推测解码正确 | 深度 0–3 可用，跨深度一致性未通过 |
| 五 | [v0.7 CPTC KV Cache](docs/plans/v0.7-cptc-kv-cache.md) | 独立控制 K/V 精度的长上下文实验 | i4r 对照、状态回滚和可重复的请求 | 保留 i4r，CPTC KV 仅离线试验 |
| 六 | [v0.8 连续批处理](docs/plans/v0.8-continuous-batching.md) | 请求级调度、流式输出、取消和显存回收 | 单请求生命周期稳定，可沿用 i4r | 四路和短时恢复通过，长期压力待补 |
| 六 | [v1.0 产品交付](docs/plans/v1.0-production.md) | 可安装的 CLI、兼容 API、容器和发布报告 | 独立服务和兼容性矩阵可复测 | 开发版已打包，正式版未发布 |

TP4、专家并行、其他 GPU 架构和更低位宽各自单独验证。

## v0.1 的历史起点

截至 [0639bf5](https://github.com/zihaomu/RadeonCPTC/commit/0639bf5de653bff2e1683afdac251107125f980e)，v0.1 原型具备以下能力。

| 运行边界 | 已有证据 | 尚待解决 |
|---|---|---|
| CPU | [单张量格式](docs/format.md)支持 2、3、4 bit 编解码 | 校准、整模目录、混合精度分配 |
| 独立 HIP | [W4A8 Down](docs/hip.md) 支持动态路由偏移、图重放和 [PyTorch](docs/torch.md) | 计算 top-k、Gate/Up、跨专家及跨卡求和 |
| Radiance 托管 | [整模适配](integrations/radiance/README.md)替换 40 层中 10,230 个非保护路由专家的 Down | 其余算子、调度、TP、MTP、KV 和服务仍由宿主提供 |

[首次双卡报告](benchmarks/results/20261222/README.md)中，128K 的 Prefill、Decode、端到端速度分别为原版的 101.31%、100.34%、101.47%。8K Decode 为 99.73%，近 1M 只有两对请求。**跨上下文的严格速度目标仍未达成。** 后续分别记录独立算子、托管整模和独立引擎成绩。

## 共同验收规则

以下约定延续[设计与性能目标](docs/design.md)和[测试方法](benchmarks/README.md)。各计划另列的样本规模、误差预算和接口属于首轮实验建议。执行前把采用的版本、判定线和样本清单写入实验记录，变更后另起一组结果。

1. **记录每轮输入。** 迁移引擎时，新旧实现使用相同的权重和请求。更换权重时新建实验组，用正式 Qwen4-35B-A3B IQR-V4 作外部对照、BF16 作质量参考。每组只改变一个主要因素，无法分离的改动按组合报告。
2. **先验证计算。** 同一权重先比解码、逐层张量和固定路由，再比自由路由与生成。无损重排要求逐位一致。浮点路径同时报告相对 L2、最大绝对误差和异常值。参考范数为零的样本单列绝对误差。换量化时报告相同目标 token 上的 PPL、平均 KL（BF16 到候选）、top-1 一致率和同一评分脚本的 GSM8K。保留逐题成败变化。
3. **锁定速度口径。** 复测现有集成版的整模性能时，固定同一对 GPU、TP2、batch 1、WHT6、MTP3、i4r、分块 2048、关闭前缀复用、贪心、自然 EOS、最多 256 个输出 token。对照 8K、128K、近 1M 的实际输入分别为 8,192、131,072、1,048,256 token。未实现某项能力时，两边一起关闭并注明差异。单卡、不同 KV 或多并发分别成组。
4. **消除顺序偏差。** 先用相同构建的两次启动估计波动，再按基线、候选、候选、基线独立启动。每对请求的输入摘要必须一致。性能组关闭诊断钩子。记录 GPU、驱动、编译参数、拓扑、主机负载、模型及程序摘要，保留失败样本与原因。
5. **分清时间来源。** 算子用 HIP 事件，服务吞吐用服务端计数，端到端用客户端单调时钟。保留首 token 时间、输出长度、解码步数、草稿提议与接受数。用同一时钟域的关键路径估算最多可省的时间。多个 rank、嵌套事件和已重叠的传输不能直接相加。效果小于重复测量的波动时先补测。
6. **判定是否持平。** 逐题计算 Prefill、Decode 的候选速度除以基线速度，端到端用基线耗时除以候选耗时。再分别取配对中位数。复核原有性能目标时，要求三种输入下三项均至少 1.00×。独立引擎的功能验收按各阶段计划执行。同时给出样本数、分启动结果和配对区间。区间跨过 1.00× 时保留不确定性。首轮近 1M 的两对样本仅用于验证可运行，扩大样本后再判断稳定性。

### 量化质量如何判断

对 Qwen4 权重改动，首轮建议沿用既有权重筛选实验（RAD-BENCH013）的质量预算。比较候选与正式 IQR-V4 在同一留出集上的配对结果。按文档或题目重采样，避免将同一段中的 token 当作独立样本。

| 指标 | 首轮建议判定线 |
|---|---|
| 平均 KL | 两者各自对 BF16 的平均 KL 相除，候选除以基线的 95% 区间上界不超过 1.05。分母为零时单列绝对差 |
| top-1 与 BF16 的一致率 | 候选减基线的 95% 区间下界至少为 −0.5 个百分点 |
| GSM8K 准确率 | 候选减基线的 95% 区间下界至少为 −1 个百分点 |
| 长文本任务 | 分开统计检索、代码、中文与英文的正确率、截断和重复后缀。对新增失败样本复查首次偏离位置 |

这些是后续实验建议，v0.1 的速度报告没有验证上述质量目标。区间跨越判定线时记录为证据不足。若希望宣称量化精度提升，还需单独证明相对改进，不能从通过质量预算直接推出。

### 每次实验留下什么

| 内容 | 最小记录 |
|---|---|
| 假设与范围 | 计划编号、唯一改动、可能节省的耗时或显存、停止条件 |
| 可复现环境 | 代码提交、模型和输入摘要、构建及启动命令、设备映射、随机种子 |
| 对照与判定 | 每个样本的指标、误差、区间、异常运行、是否采纳和重新评估的条件 |
| GitHub 记录 | 更新对应任务复选框，填写实现提交、验证提交或报告链接，同步 [CHANGELOG](CHANGELOG.md) |

建议将小型汇总放入 `benchmarks/results/<日期>-<实验名>/`，沿用[首份配对报告](benchmarks/results/20261222/README.md)的结构。原始权重、提示词、token、凭据、主机路径和生成的二进制留在本地。每个重点提交在正文写清动机、改动、验证结果和限制。验收表中的未完成项在对应计划中跟踪。

## 正式发布前仍需完成

1. [尾部 600 条记录的续转测试](benchmarks/results/20261222-full/recovery.json)已通过。继续核验不同校准轮次的变化，覆盖存储故障与已确认写入损坏。
2. 追踪 MTP 深度切换时首次分歧前的主干 logits、递归状态和 KV，覆盖强制拒绝与取消。默认 MTP0。
3. 在独立启动中增加长窗和 Decode 对照，跟踪截断与 MTP 接受率。[补充 Top-1 复验通过](benchmarks/results/20261222-full/quality.md)，保留首轮不确定性，继续复查 GSM8K 截断题。
4. 补多请求长时运行、内存压力、故障恢复与第二台干净主机验证。尚未发布稳定版，未分发镜像或模型。
5. 按[独立交付检查](docs/plans/v1.0-production.md#实施任务)核验构建依赖、服务调度、分层 KV 恢复与原生 TP1、TP2 路径。现有集成版数据继续作为迁移对照。
