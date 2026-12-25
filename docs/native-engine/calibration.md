# Direct 的草稿蒸馏、八行布局与 QSA 索引

[实测和采用结论](../../benchmarks/results/20261225-calibrate/README.md) · [上一轮复现流程](verification-horizon.md) · [原生构建](direct-optimization.md)

适用于 Qwen4-35B-A3B、MAD Gate/Up、CPTC4 Down、i4r KV、BF16 索引和贪心目标。保留 Rust 调度与 C++ Direct 的边界。所有新增路径独立启用。权重、草稿文件、KV 序列化和服务接口保持兼容。

## DFlash2 位置分段蒸馏

[教师采集](../../src/direct/dflash.hpp)在目标验证后记录请求号、轮次、位置、目标 ID 和十六个候选的 ID、语言模型分数及前驱转移分数。每轮仅保留已接受位置和首个不匹配位置。后续位置以错误前驱为条件，不能当训练样本。采集会触发主机复制与落盘，计时必须关闭。文件由进程独占新建，可能含可还原用户输入或输出的信息。本实验使用[合成请求](../../benchmarks/teacher_prompts.py)。

[离线拟合](../../tools/distill_selector.py)会检查前驱、词表范围和请求顺序。48 条请求依次划成 32 条训练、8 条校准、8 条留出。首位、第 2–3 位、第 4–7 位各拟合四个系数，对 LM 分、转移分、第一和第二名指示变量进行线性组合。目标在候选内时使用带 L2 正则的条件交叉熵。校准在独立请求上拟合两参数逻辑回归，将入围最高概率的对数几率映射为命中概率，包含目标未入围的失败样本。

[策略格式](../../src/direct/draft_policy.hpp)以 `RCDFPOL1` 开头，按三个位置段各写六个浮点数，顺序为上述四个系数、截距、斜率。策略随 HIP Graph 参数传入。草稿网络保持冻结，目标模型仍验证每一枚 token。策略与路径搜索、提示查找、BF16 重排互斥。不同主干、草稿或量化配置应重新拟合。

### 采集和比较

按上一轮的复现流程生成 perf、mix、扩展题、草稿文件和关闭推测的参考。执行到定义好 `horizon_draft` 为止。使用独立空目录保存新轨迹，避免复用旧标签。拟合依赖 NumPy，生成提示依赖 tokenizers。下面在同一个 Bash 会话中运行。

```bash
unset RCPTC_ADAPTIVE RCPTC_PREFIX_WIDTH RCPTC_AUDIT_GREEDY RCPTC_DRAFT_POLICY
python3 benchmarks/teacher_prompts.py "$TOKENIZER" "$RUN/teacher.ids"
RCPTC_TEACHER_TRACE="$RUN/examples.txt" RCPTC_DRAFT_BUDGET=1 horizon_draft 2 labels teacher 16384 128
python3 tools/distill_selector.py "$RUN/examples.txt" "$RUN/distilled.txt" > "$RUN/fit.json"
python3 tests/distill_selector.py

RCPTC_DRAFT_BUDGET=1 horizon_draft 2 budget perf 16384 96
RCPTC_DRAFT_BUDGET=1 RCPTC_DRAFT_POLICY="$RUN/distilled.txt" horizon_draft 2 budget_fit perf 16384 96
python3 benchmarks/direct_windows.py "$RUN/oracle.jsonl" "$RUN/"{budget,budget_fit}.jsonl

horizon_case 1 mix-oracle mix 16384 96 --mtp 0
RCPTC_ADAPTIVE=1 RCPTC_PREFIX_WIDTH=1 horizon_draft 2 mixed mix 16384 96
RCPTC_ADAPTIVE=1 RCPTC_PREFIX_WIDTH=1 RCPTC_DRAFT_POLICY="$RUN/distilled.txt" horizon_draft 2 trained_mix mix 16384 96
python3 benchmarks/direct_windows.py "$RUN/mix-oracle.jsonl" "$RUN/"{mixed,trained_mix}.jsonl
```

固定预算只按剩余位置选允许的最大宽度，可隔离排序效果。自适应模式还受置信度和运行时间影响。留出集命中按原轨迹计，换掉一个词会改变后续前驱。必须另跑完整请求，报告每轮接受草稿数及每次目标调用提交数。后者包含纠错与普通单步，排除首枚。

## RDNA4 八行验证

- `RCPTC_SCREEN_PAIR8=1` 配合 `RCPTC_HEAD_SCREEN=1` 和 `RCPTC_SCREEN_WMMA=1`。在同一个 16×16 WMMA 中，前八行放 INT8 激活，后八行放独立量化的剩余误差，共享一次权重读取。重新计算误差上界，用原 BF16 点积决胜。两种筛选的落选块可能不同，单测分别检验各自分块归约并对照所有全局并列第一。
- `RCPTC_EXPERT_PANEL8=1` 在 TP2 整专家分片的八行验证中启用 Gate/Up 和 Down 分块。每八个 lane 连续读取 128 字节，四个 wave 各用独立的带填充 LDS 区重排权重。沿 K 维按原顺序缩放累加，保持原有路由和 BF16 舍入。用 `RCPTC_EXPERT_WMMA8=1` 单独复测旧布局。两者都需要按专家分组，少量重复路由可能无法摊薄分组与同步开销。
- `RCPTC_EXPERT_PANEL_DOWN8=1` 只将 Down 改用 LDS 布局。Gate/Up 融合内核按照逆排列直接写出 Down 的输入。与完整的 `RCPTC_EXPERT_PANEL8=1` 互斥。
- 设置 `RCPTC_BENCH_PANELS=1` 后运行 `direct_gpu_test`。每个活跃专家分别接收 1、2 或 8 条路由，单卡固定 32 条活跃路由。比较同一组权重和激活下两个布局的算术与时间。独立的词表实验覆盖半个词表的 124,160 行。

## QSA 长窗口

`RCPTC_QSA_WAVES=1` 在索引步长至少 8192 组时启用。每个查询用 32 个 wave 并行统计，热门直方图桶分八份。对四字节依次做基数选择，定位第 512 大分数。按连续时间段合并严格较大与相等项的前缀计数，平分取较早位置，重新排序后展开为四枚一组的索引，保留不满一组的因果尾部。没有提前预测或跨层复用索引。打分另有 `RCPTC_QSA_TILE=1`，每块处理 16 条查询与 64 个键，保持原先浮点累加顺序。

```bash
RCPTC_BENCH_SPARSE=1 direct_gpu_test
export RCPTC_ADAPTIVE=1 RCPTC_PREFIX_WIDTH=1 RCPTC_AUDIT_GREEDY=1
horizon_draft 1 code1m code-1m 1048576 128
RCPTC_QSA_WAVES=1 horizon_draft 2 qsa1m code-1m 1048576 128
python3 benchmarks/direct_horizon.py "$TOKENIZER" "$RUN" --extended --run qsa1m --reference "$RUN/code1m.jsonl"
```

[微基准](../../benchmarks/direct_sparse.hpp)逐位比较分数与选中位置。整模长窗检查完整输出 ID 和结束原因，再从相同 Prefill 状态逐枚重算后缀。审计在请求计时之外，不能单独证明前缀正确性。

## 双卡流水

`RCPTC_ROUTE_PUSH=1` 让主卡的 Hadamard 和量化内核直接写本地激活和副卡输入，同时发送路由、逆排列、分组边界及缩放。仅适用于 TP2 整专家、小行数且无需 WMMA 分块元数据的请求。副卡照常等待生产完成事件，跳过整包复制。主卡的本地专家及共享分支可以与副卡计算重叠。每层的完成事件仍保护结果合并和下一次缓冲区复用。

`RCPTC_EXPERT_STRIPE=1` 在上传时按原专家号奇偶分卡。路由先按原编号决出 top 8 再映射，保护专家保留在主卡。每张卡仍拥有 128 个槽位。加 `RCPTC_TRACE_BALANCE=1` 可统计宽度八的实际副卡路由数和逐层绝对差，包括热身。负载差按每层两个卡的路由数之差的绝对值除以 64，再取均值。该计数无法反映保护专家耗时、内存带宽或每个计算单元的利用率。诊断单独运行。跨卡字节为逻辑载荷，不能等同于 PCIe 总线实测。

### 用同一批真实路由比较两种分卡

在未开启自适应宽度的 TP1 上，`RCPTC_STUDY_OWNERS=1` 对每个八行验证层分别统计按编号范围分卡和按奇偶分卡的预期路由数。两种方案都将保护专家计在主卡。离线根据第一组输入的绝对差逐层决定分卡，平手保持原分法。第二组输入只用来检验固定方案。统计包含每次启动的预热请求，额外内核只用于计数。

```bash
unset RCPTC_ADAPTIVE RCPTC_PREFIX_WIDTH RCPTC_AUDIT_GREEDY RCPTC_DRAFT_BUDGET
RCPTC_STUDY_OWNERS=1 horizon_draft 1 owner_fit perf 16384 96
RCPTC_STUDY_OWNERS=1 horizon_draft 1 owner_eval mix 16384 96
python3 tools/owner_map.py "$RUN/owner_fit.log" "$RUN/owner_eval.log" > "$RUN/owners.json"
layout=$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["layout"])' "$RUN/owners.json")
RCPTC_EXPERT_MAP="$layout" RCPTC_TRACE_BALANCE=1 horizon_draft 2 map_trace mix 16384 96
RCPTC_EXPERT_MAP="$layout" RCPTC_ROUTE_PUSH=1 horizon_draft 2 map_push mix 16384 96
```

`RCPTC_EXPERT_MAP` 按层号从 0 到 39 写 40 个字符。0 表示按前后半区分卡，1 表示偶数在主卡、奇数在副卡。不能同时开启全局奇偶分卡。该方案只在加载时决定布局，运行时没有专家迁移。单卡统计无法测量双卡等待或验证物理 P2P。
