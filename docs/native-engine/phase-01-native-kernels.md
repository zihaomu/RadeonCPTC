# Phase 1 · 独立原生内核库

[八阶段总览](README.md) · [下一阶段 · Qwen4 执行器](phase-02-qwen4-executor.md)

**首版实测** · [6e2394e](https://github.com/zihaomu/RadeonCPTC/commit/6e2394efaacbc6291e2c4b0b32427f236d40dff1) · [交付记录与边界](../../benchmarks/results/20261223-native-engine/README.md) · [复现](run.md)

已独立构建和回放第 0 层完整及两份 Down 切片。权重、路由来自真实文件，A8 为确定性构造。尚未完成真实激活夹具和 HIP Graph 验收。

**交付目标**是在没有 Radiance 检出目录、构建树或内部 ABI 的环境中，用本仓库和 ROCm 在 gfx1201 上运行真实 MoE 投影及 Qwen4 的代表性计算块。第一项提交用一个真实 Down 层证明独立调用链可行。

## 架构设计

从[现有 HIP 库](../hip.md)与[公开头文件](../../include/radeoncptc/hip.h)开始。保留已有的张量解码、设备路由和图重放能力。将[整模适配器](../../integrations/radiance/r4d_cptc.hip)用作行为参考，逐项剥离张量获取、调度、队列和宿主错误处理。外部对照可预先导出数据，测试进程只读这些输入。

首轮固定 CPTC4 Down、MAD Gate/Up 和受保护的 BF16 专家。按检查点实际编码派发。已有 CPTC4 Gate/Up 合成测试不能替代 MAD 权重验证。矩阵按 `N × K` 标记，TP1 Down 为 `2048 × 512`，TP2 局部为 `2048 × 256`。这里只回放分片，跨卡归约留到 Phase 7。

## 核心数据结构与接口

| 对象或调用 | 数据与责任 |
|---|---|
| `TensorView` | 地址、字节范围、设备、类型、形状、步长及布局。调用方保留底层分配至完成事件结束 |
| `RouteMap` | 排序后的行、专家偏移、逆置换和路由权重。偏移长度为专家数加一，首项为零，末项为路由行数 |
| `KernelPlan` | 声明可用编码、对齐、形状、工作区和实现来源。禁止静默改用其他权重编码 |
| `prepare(op, views) → KernelPlan` | 捕获图之前校验元数据，给出所需空间或具体拒绝原因 |
| `launch(plan, inputs, outputs, scratch, stream) → completion` | 请求方提供独占临时空间与流，异步错误在完成点上报 |

动态路由先映射到 `rcptc_workspace_size` 和 `rcptc_run_routed`。测试侧检查设备偏移的单调性和边界。热路径无需为每轮路由直方图回读 CPU。

## 实施任务

- [ ] **P1-01 · 真实 Down 回放。** 固定一层的权重平面、真实路由、排序前后输入、尺度和期望输出。用自有加载代码解码并核对完整及局部分片。记录首个不一致的专家、行和通道。
- [x] **P1-02 · 完整 MoE。** 接通归一化、路由 top-k、重排、Gate/Up、激活量化、Down、加权归并与共享专家。固定路由通过后才打开自由路由。
- [ ] **P1-03 · 混合注意力块。** 接入 QSA 索引和 i4r 页读写、GDN 卷积与递归更新、PLE 历史。逐块输出状态摘要与下一步读回结果。
- [ ] **P1-04 · 独立构建。** 核对目标依赖、动态链接和实际加载库，保留[来源与许可](../../THIRD_PARTY.md)。先验证 eager，再在地址固定时变更输入和路由重放 HIP Graph。

## 测试方案

下列命令运行已有 GPU 回归入口。新增的真实层和混合块测试随任务接入。执行 GPU 用例前选择已预留的 R9700。

```bash
cmake -S . -B build-native -DRCPTC_HIP=ON -DBUILD_TESTING=ON \
  -DCMAKE_BUILD_TYPE=Release -DCMAKE_HIP_ARCHITECTURES=gfx1201 \
  -DCMAKE_HIP_COMPILER=/opt/rocm/llvm/bin/clang++ \
  -DCMAKE_HIP_COMPILER_ROCM_ROOT=/opt/rocm
cmake --build build-native --target gpu_test
ctest --test-dir build-native -R '^gpu$' --output-on-failure
```

覆盖空专家、极端倾斜、相同专家被多行命中、非连续权重、工作区不足、错位输入和两条独立流。用可精确表示的夹具检查索引和位流，用真实数据报告相对 L2、最大绝对误差及非有限值。分别测重排、算子、同步和整层时间。

## 验收标准

- 干净检出可编译并运行。构建日志、链接与加载记录没有宿主核心或插件依赖。
- 位流与重排逐元素相符，真实 MoE、QSA、GDN 和 PLE 各有参考对照并满足事先记录的数值预算。状态写回须在下一步读回验证。
- 图重放与同路径 eager 一致，非法输入在调用边界明确失败。若优化实现未通过，保留已通过的自有通用实现或明确报错。
