# RadeonCPTC 主线计划 · Rust 调度、C++ Direct 执行与 HIP 计算

2026-12-24 决策通过 · [启动独立服务](service.md) · [里程碑](#实施顺序) · [首批提交](#首批提交) · [验收方法](#验收方法) · [实测进度](progress.md) · [现有 Direct](direct.md)

**我们要交付一个能管理长会话的独立 Radeon 推理服务。** Rust + Tokio 接管请求、会话和存储策略。C++ Direct 保留逐轮执行、显存和多卡同步。HIP 负责设备计算。三层通过同一份已提交会话状态协作。服务的构建和推理路径无需 Radiance、FreeToken、PyTorch、ATen 或 Python 模型进程。

首个可用版本要让一个短请求在另一个请求做长 Prefill 时开始流式输出。取消长请求后，短请求继续生成，结果与独立运行相同。下一步让 128K 会话跨进程恢复，三个 Agent 能共享历史、独立生成和回滚。最后分别评估可服务会话数、恢复延迟、交互尾延迟和单请求速度。

本次确定技术方向与验收顺序。**M1–M8 已有首版实现。** [实测范围与限制](../../benchmarks/results/20261224-service/README.md)按入口和配置分别记录。 [原八阶段](README.md)保留功能定义和历史证据，本文决定新服务的开发顺序和语言边界。[九项任务](progress.md#九项任务)继续跟踪数值与性能问题。

## 目标架构

```mermaid
flowchart TB
    api["OpenAI 兼容 API<br/>HTTP · SSE"]
    subgraph rust[" "]
        front["Rust + Tokio 控制层<br/>请求管理 · 分词 · 取消"]
        sched["优先级与准入<br/>连续批处理"]
        session["会话与前缀缓存<br/>Agent 分支与回滚"]
        tier["三级 KV 管理<br/>GPU ⇄ RAM ⇄ NVMe SSD"]
        front <--> sched & session & tier
    end
    bridge["批次级 C ABI<br/>有界命令队列与完成队列"]
    subgraph direct[" "]
        runner["Token 调度<br/>Prefill · Decode"]
        spec["MTP 验证与回滚<br/>DFlash2 实验"]
        pool["GPU 页表与显存池<br/>传输与回收"]
        dispatch["C++ Direct 执行层<br/>HIP Graph · TP1 / TP2"]
        runner & spec & pool --> dispatch
    end
    hip["HIP 计算层<br/>CPTC4 · WMMA · MoE<br/>QSA · GDN · PLE"]
    gpu["Radeon AI PRO R9700<br/>单卡或双卡"]
    api <--> front
    sched & session & tier <--> bridge
    bridge <--> runner & spec & pool
    dispatch --> hip --> gpu
    classDef boundary fill:#21354a,color:#ffffff,stroke:#21354a
    classDef policy fill:#fff2e7,color:#703108,stroke:#da8c50
    classDef device fill:#e3f3ef,color:#10473e,stroke:#489281
    class api,bridge,gpu boundary
    class sched,session,tier,front policy
    class runner,spec,pool,dispatch,hip device
    style rust fill:#fffaf4,stroke:#da8c50,color:#703108
    style direct fill:#f6fbfa,stroke:#489281,color:#10473e
```

图中是交付目标。当前双卡的实际分工见 [Direct 执行图](direct-architecture.png)。[FreeToken](direct.md#数据流和资源归属)提供分块调度、请求表和状态池的设计参考。保留 Direct 的 C++ CLI 作为独立入口与性能对照，它可以绕过服务层调用同一个执行器。

## 从哪里开始

以 [46a11a9](https://github.com/zihaomu/RadeonCPTC/commit/46a11a93afb681fff51ec40975c02b4a4cc9fd14) 为迁移起点。开发夹具采用 Qwen4-35B-A3B、CPTC4 Down、MAD Gate/Up、i4r KV 和 gfx1201。权重、容器及量化配方继续允许演进。

| 迁移前的能力 | 可复用部分 | 迁移任务与约束 |
|---|---|---|
| [Direct 入口](../../src/direct/main.cpp) | 加载一次模型，按输入 ID 运行，支持多槽轮转 | 读取下一行可能阻塞，按输入顺序返回完整响应。拆出可调用的执行器并逐轮返回增量 |
| [Runner](../../src/direct/engine.hpp) 与 [Pool](../../src/direct/pool.hpp) | 分块 Prefill、单步 Decode、每页 256 个 token、按槽独立的 GDN、卷积和 PLE 状态 | 准入按最坏长度预留，终止直接释放槽位。加入代次、排空、共享页和显式导出恢复 |
| [TP2](../../src/direct/peer.hpp) 与 [MTP](../../src/direct/predictor.hpp) | 双卡分片路由专家与词表投影，验证 1–3 个草稿并回滚 | 注意力与递归计算仍在 GPU 0。TP2 默认使用显式流，单请求可试用分段 HIP Graph，MTP 限单槽。多槽混批与多卡故障要单独验证 |
| [早期独立原型](../../benchmarks/results/20261223-native-engine/README.md) | 128K 恢复、会话迁移、共享前缀和分支的测试场景 | 在 Rust + Direct 上重建并复测。现有 Python / ATen 结果仅作对照 |
| [集成版服务](../runtime.md) | 客户端行为、请求集和独立性能对照 | 保留原命令，单独发布新服务入口。禁止缺功能时静默调用集成版 |

Direct 当前上下文参数上限为 256K，已有 [8K、128K 的本地 CLI 测量](../../benchmarks/results/20261224-direct-parallel/README.md)。近 1M 属于[集成版测试](../../benchmarks/results/20261223-tp1/README.md)。扩窗需要单独验证地址范围、工作区、显存和任务质量。SSD 可恢复历史总量与单请求可执行窗口分开报告。

## 谁做决定

| 决定 | 唯一负责方 | 另一层可见的内容 |
|---|---|---|
| 谁先运行、每轮给多少输入行和输出额度 | Rust 请求调度器 | C++ 收到有序请求和上限，资源不足时明确拒绝，不能自行替换请求 |
| 哪些 token 已提交、谁能读同一段前缀、何时向客户端发送 | Rust 会话管理器 | C++ 只生成本轮结果及状态句柄，永不直接写客户端 |
| 逻辑页版本、驻留策略、RAM 与 SSD 配额、快照发布 | Rust 三级 KV 管理器 | C++ 接收固定版本的传输请求，返回有效字节和完成状态 |
| 物理槽位、GPU 页表、锁页缓冲、流与事件 | C++ Direct | Rust 获取不透明句柄、代次、可用容量及传输完成通知，不能直接重用物理页 |
| 批内行布局、Graph、TP 通信、草稿验证和设备写入顺序 | C++ Direct | Rust 获取实际消费数、已验证 ID、停止原因、耗时及错误 |
| 算子执行 | HIP 内核 | 接受张量、形状、偏移和流，不读请求队列或文件 |

Rust 可以在 GPU 忙时接收请求、处理断连、预备下一批和读盘。一个执行器绑定一个专用工作线程，TP2 的两个流由同一执行器协调。Tokio 工作线程不等待 HIP 同步。首版每个会话最多一轮在途，下一轮必须使用上轮已确认的游标。

### 一轮请求怎样完成

1. Rust 从 C++ 查询能力与容量，按请求长度、输出上限、页和槽位预算准入。初版沿用 `ceil((input + max_new - 1) / 256)` 预留页，同时检查原始长度限制。C++ 在执行前复核整批，预留失败不得推进其中任何请求。
2. Rust 优先服务临近时限的 Decode，给长 Prefill 保留进度。首轮采用固定分块，后续用等待时间调整。以批次传递 ID 和预算，模型权重与 GPU 状态留在执行器内。一次批次可以只完成一块 Prefill，返回零个输出。
3. C++ 安排设备计算，等本轮涉及的流与 rank 完成，返回每个请求的进度和已验证 ID。Rust 串行处理完成与取消，核对请求代次、起始游标和批次号，再一次性提交游标、状态引用和输出序号。只有已提交结果进入 SSE 队列。
4. 客户端取消时停止发新工作。已在途的计算或传输继续持有资源，完成后回收。若取消先于提交，该结果不再发布。若提交在先，保留原提交点。每个请求仅有一个终止结果。

**游标例子。** 128K Prefill 后采样出 `x`，此时 `consumed = 131072`，`pending = x`。恢复时下一步消费一次 `x`，不再向客户端重发它。MTP 若只接受 A 并输出修正 X，则递归状态只推进到已消费的 A，X 仍待消费。不能仅依据已返回的 token 数重建状态。

### C ABI 与命令队列

下表描述目标契约。当前同步 ABI 通过调用顺序、带代次句柄和起始位置对应完成结果。批次号用于 Rust 跟踪，输出上限在准入时传入。快照通过同步导入导出复制，文件操作由 Rust 在阻塞线程池执行。完整函数签名见 [direct.h](../../include/radeoncptc/direct.h)。Rust 内部使用有界命令队列和完成队列，专用线程从队列取出命令后同步调用 C ABI。首版保留 Direct 的同步点，不在每个算子、模型层或草稿位置跨语言调用。

| 操作 | 契约 |
|---|---|
| `open / capabilities` | 检查 ABI 版本、结构体长度、模型、TP、Graph、MTP、槽位及上下文限制。返回执行器句柄和实际能力 |
| `admit` | 复制输入 ID，分配私有状态，返回带代次的句柄。区分永久超限和临时容量不足 |
| `step(batch)` | 输入批次号、会话代次、起始游标、行预算与输出额度。返回进度、结果序号、增量 ID、终止状态与资源计数 |
| `retire / drain / close` | 取消由 Rust 登记，工作线程待本轮结束再退役句柄。关闭时停准入、排空、释放。旧代次不能操作新槽位 |
| `export / import / transfer` | M5 起扩展。通过版本化描述符与受控缓冲搬迁数据。完成前保留源副本与目标空间 |

C 头文件只用定宽字段、显式长度、状态码和不透明句柄。调用方提供输出缓冲，容量不足在运算前返回。同步调用结束后不保留借入指针。异步传输使用单独的缓冲租约。C++ 异常在边界内转成错误，Rust 的不安全调用集中在一个封装模块。为取消和完成保留独立容量，慢客户端不能堵住设备排空。

**失败处理。** 现有 Runner 会原地更新递归状态。M1–M4 中，取消或执行中途失败后销毁受影响的私有状态，不能只回退游标继续运行。设备错误且无法确认写入范围时隔离整个执行器。M5 起只允许从完整的已提交快照恢复。TP2 任何一侧失败都禁止发布该轮结果。

## 实施顺序

M1–M8 是新服务的交付顺序。最后一列对应[原计划](README.md#八个阶段)中的能力编号。勾选前须在[进度表](progress.md#进展记录)附上实现提交、可复现报告和仍受限的配置。旧原型通过的项目在此重新验收。

| 实现提交 | 里程碑 | 交付与通过条件 | 原 Phase |
|---|---|---|---|
| [M1](https://github.com/zihaomu/RadeonCPTC/commit/d92530f) | **M1 · Direct 库与 C ABI** | CLI 和 C 调用方共用同一执行器。保留 CLI 参数与 JSON 语义，单槽逐轮 ID、停止原因和资源回收对齐。原 TP2、MTP 与 Graph 用例无退化 | 1、2、7 |
| [M2](https://github.com/zihaomu/RadeonCPTC/commit/ac7b565) | **M2 · Rust 驱动** | Rust 在同一进程中按 ID 驱动 TP1、贪心、MTP0。模拟执行器可跑无 GPU 测试。实卡验证取消、槽位复用、队列满和正常关闭 | 2、3 |
| [M3](https://github.com/zihaomu/RadeonCPTC/commit/eecfb7a) | **M3 · 流式服务** | 提供 `GET /v1/models` 和 `POST /v1/chat/completions` 的文本子集。支持普通响应和 SSE，核对模板、分词、Unicode 增量、EOS、用量及断连。拒绝不支持的采样和工具参数 | 2、3 |
| [M4](https://github.com/zihaomu/RadeonCPTC/commit/d76658c) | **M4 · 在线连续批处理** | 从单槽扩至 2、4 槽。新请求中途加入，长 Prefill 持续推进，取消后可补位。验证一次前向处理多个会话，报告每次前向的实际请求数和行数。多槽串行轮转只作对照 | 3 |
| [M5](https://github.com/zihaomu/RadeonCPTC/commit/451b5d6) | **M5 · 共享前缀与持久化** | TP1、MTP0 下实现同域前缀复用。128K 会话退出后恢复，完整命中时历史重算为零，续写与未中断对照逐 ID 一致。损坏或配置不兼容时拒绝加载 | 3、4 |
| [M6](https://github.com/zihaomu/RadeonCPTC/commit/9fa3ff3) | **M6 · 三级存储与 Agent** | 限制 GPU 与 RAM 预算，触发真实 NVMe 写入和回读。恢复后派生三个分支，独立续写、取消和回滚，与三次单独执行对齐。报告共享节省和峰值 | 5、6 |
| [M7](https://github.com/zihaomu/RadeonCPTC/commit/a642190) | **M7 · 双卡与推测接入服务** | 先验证 TP2、MTP0 的提交与故障隔离，再按单槽 MTP1–3 验证接受、拒绝和 EOS。多槽 MTP、TP2 Graph、DFlash2 按独立能力开关验收 | 7、8 |
| [M8](https://github.com/zihaomu/RadeonCPTC/commit/9a500d1) | **M8 · 独立交付** | 干净主机构建 CLI 和服务，检查运行时依赖，复跑混合负载、故障注入和重启。发布支持矩阵、性能报告、升级与回退说明后再切换默认入口 | 1–8 |

主依赖为 **M1 → M2 → M3 → M4 → M5 → M6**。M7 的无推测双卡服务可在 M3 后并行验证，涉及会话迁移的组合等 M5、M6 完成后再测。M8 汇总已通过的配置。DFlash2、动态量化、活跃请求逐层读 SSD 和近 1M 扩窗单列为实验，未验证的组合保持关闭。

### 首批提交

首个开发目标是让 CLI 和 Rust 驱动共用一套执行逻辑，各自启动时只加载一次模型。实施记录见上表和[进度页](progress.md)。

- [x] **M1.1 先固定对照。** 复用 [Direct 负载生成器](../../benchmarks/direct_parallel.py) 和 [ID 校验](../../tests/direct_score.py)，记录旧 CLI 的 11 条短请求、8K 与 128K 结果、启动配置及计数。新接口逐轮检查位置和句柄，旧 CLI 只保留完整响应。性能跑次关闭额外跟踪。
- [x] **M1.2 拆分所有权。** 从[原命令行入口](https://github.com/zihaomu/RadeonCPTC/blob/74f3211/src/direct/main.hip)提取模型、Peer、权重区、临时工作区和 Runner 的生命周期。CLI 只保留参数与离线输入输出逻辑。把 `advance` 和 `speculate` 结束时的隐式释放统一改为显式退役，覆盖异常与提前 EOS。
- [x] **M1.3 提供最小 C 接口。** 在 `include/radeoncptc/direct.h` 定义版本与能力，在 `src/direct/` 实现边界。先支持单槽 TP1 的增量调用，接入 [CMake](../../CMakeLists.txt)。用纯 C 调用方验证非法 ID、页边界、重复退役、旧代次和缓冲不足。
- [x] **M2.1 建 Rust 工作区。** 在 `rust/` 下分离 ABI 封装、调度器与服务入口。先用可控制完成顺序的模拟执行器验证队列和资源生命周期，再经 C ABI 回放同一 ID 文件。纯 C++ CLI 构建无需 Cargo。
- [x] **M2.2 首次端到端对照。** 比较旧 CLI、共用库的新 CLI、Rust ID 驱动。通过后接入 HTTP，文本编码对照[现有模板](../../python/rcptc_native/chat.py)，避免把输入差异归因于调度。

### 首个在线演示

M4 使用 TP1、MTP0、两个槽位、16K 共享页预算、512 token 分块和每请求最多 128 个输出。先关闭前缀复用，分别串行运行 A、B、C，记录输出对照。用调度事件触发请求到达，使同一场景可以重复回放。

1. 提交 8K 的 A。A 完成第一个 Prefill 块后送入 128 token 的 B。要求 A 完成 Prefill 前就收到 B 的首个可见输出。
2. 收到 B 的首个输出后取消 A，随即提交 2K 的 C。A 只产生一个终止结果，已排队的旧代次事件不能写入 C。记录从取消到槽位可用的时间。
3. 比较 B、C 与串行对照的全部输出和停止原因。换一轮保留 A，在 B 结束后连续补入短请求，检查 A 每轮等待及完成情况。另用两条同时可解码的请求检查真实合批。

### 会话与存储的验收场景

| 场景 | 预期行为 |
|---|---|
| 前缀匹配 8K，完整递归快照只有 6K | 只复用 6K，再执行剩余 2K。按访问域和 `StateKey` 隔离，分词器、模板、权重、KV 布局、数学路径或分片不兼容时禁止命中 |
| 暂停后进程退出 | 冻结同一提交点的 KV、QSA 索引与尾部、GDN、卷积、PLE、历史 ID 和游标。按[快照发布协议](phase-04-persistent-inference.md)写入、校验、同步后发布。恢复时重新建页表与设备句柄 |
| RAM 已满且有新会话 | 先迁出暂停会话，保留读回所需的锁页缓冲。GPU、RAM、NVMe 分别计费，迁移期间源与目标同时计费。按[分层预算](phase-05-tiered-memory.md)记录实际读写量 |
| A 写盘时取消，B 请求同一槽位 | A 的在途操作持有缓冲直到完成，B 只能使用安全资源。A 的旧完成事件只能释放其持有的引用，禁止修改 B 的映射或结果 |
| 三个 Agent 从同一点分叉 | 整页只读共享，尾页写时复制，递归状态独立。分支回滚增加代次，清理私有页，保留其他分支和原始快照。详见[分支语义](phase-06-agent-fork.md) |
| 双卡中一张超时、SSD 写满或读取损坏 | 设备失败停止相关批次提交。存储失败不发布新快照，保留上一有效副本。显式报告错误，禁止将重算记为恢复命中 |

首轮 SSD 只处理暂停会话。活跃 QSA 在 GPU 上根据真实索引取数。[残差外推、逐层线性预测头、动态提前量](kv-lookahead.md#暂缓的研究方向)继续暂缓。现有提前选择实验默认关闭。

## 验收方法

按[共同验收规则](../../ROADMAP.md#共同验收规则)固定 GPU、权重与输入摘要、分块、索引舍入、TP、图和草稿深度。首轮以 TP1、i4r、贪心、MTP0、512 token 分块和 BF16 QSA 索引为对照，Graph 开关分别成组。先核对输出，再比较速度。

| 测试 | 方法和首轮判据 |
|---|---|
| 正确性 | 对固定数学路径逐请求比较输出 ID、停止原因、已消费位置与待消费 token。覆盖 255、256、257 token 边界和输出上限。长输入另验加法函数及回执码，保留失败样本 |
| 控制层代价 | 同一 ID 负载，比较旧 CLI、新 CLI、Rust ID 驱动。分别记录队列等待、跨语言调用、GPU 空闲间隙和整请求耗时。8K、128K 分组，排除模型加载、分词和网络 |
| 在线调度 | 单独用客户端时钟测 HTTP。并发 1、2、4，混合短请求和长 Prefill。记录首 token、相邻输出时间 P50/P95/P99、吞吐、最长排队、取消到释放时间及峰值显存。SSE 合并多个 token 时区分消息间隔与模型提交间隔 |
| 公平性与回收 | 运行可重放的长短到达序列，注入慢消费者、队列满、重复取消、迟到完成、进程退出。每个已准入请求都有进度或明确终止。排空并清理可释放缓存后，页、槽位、在途传输和活跃请求计数回到初始值 |
| 恢复收益 | 比较完整重算、RAM 恢复、热文件和冷盘恢复。分开记录启动、加载、状态恢复、首 token、历史重算量、读写量和相同预算下的会话数。未确认真实盘读时只称文件读取 |
| 推测收益 | 对同输入的 MTP0 核对逐 ID、接受数、修正位置和 EOS。按请求报告总耗时与首 token，单列验证和回滚成本。只有质量和时延同时通过的组合才考虑自动选择 |

**建议的首轮性能预算。** 在 M2 先用两次独立基线启动估计波动，再按基线、候选、候选、基线交替启动。每档每次启动预热后至少取 5 对等长请求，比较 Rust ID 驱动与共用库 CLI。目标为 Prefill 和 Decode 配对速度比的中位数均达到 0.98，端到端耗时比中位数不超过 1.02。报告样本数与区间，跨越判定线时补测。该预算只衡量新增控制层。服务并发压测另列负载和样本数，不用几条长请求推断 P99。

**回退与记录。** 任一正确性或资源隔离检查失败，保持上一个通过的入口和配置。新服务显式拒绝未支持的组合。每个关键提交在[进度表](progress.md)更新里程碑、测试范围和下一步，实测落到 `benchmarks/results/`。保留 Direct CLI 独立复现故障，现有集成服务在 M8 评审前维持原入口。
