# Qwen4 同轮树形验证实验

本目录供 Qwen4-35B-A3B、CPTC4 MoE Down、RadixArk DFlash2、双 R9700、TP2、Batch 1、i4r KV 使用。两个实验构建独立于发布包。保留现有 MTP3 配置和模型文件。权重准备见[上一轮的构建说明](../dflash2/README.md)。

## 同一轮验证两条路径

一个验证块含已提交的锚点和七个草稿位置。候选来自两卡词表分片的重排结果。每步用前驱 token 对候选重新打分。主路径上可分叉的前三个位置保留次选项，并根据次选项重新计算后继。自动模式在最佳和次佳得分差小于 1.75 时允许分叉。这个阈值仅供实验。

QSA 每四个 token 一页。令锚点位置为 `b`，第一个可用分叉深度为 `j = (-b) mod 4`。若 j 为 0，或没有满足条件的次选项，则使用直链。否则，物理行 j 和 j+4 具有相同逻辑位置和父节点，第二支占用 4−j 个位置。两条分支共享一次主干前向。两支分别拥有独立的物理页，备选分支最多填入三行，因而无需创建另一份完整块索引。代价是主路径变短。当前只支持这一种二叉布局，不能递归分叉。

| 子系统 | 处理方式 |
|---|---|
| QSA | 按逻辑深度限制完整页，备选节点读取自己的部分页，原始 key 尾部按物理行写入。仅在有解码行时强制树选择 |
| GDN | 卷积按父链读取。精度版在分叉前保存共同状态，切换路径时恢复，每个增量更新沿用直链运算顺序 |
| PLE | n-gram 和空洞卷积沿父链回溯，越过锚点后读取已提交历史 |
| KV 和停止条件 | 主机和设备均按目标模型选择走树，遇 EOS 截断。收拢主 KV、QSA 环形尾部、卷积历史和 GDN 记录，草稿 KV 只映射已选路径 |
| DFlash2 | 融合模式把 TP2 两组各 32 个候选的合并、前 16 名筛选、条件打分和备选路径生成放在同一个 HIP 内核。保留跨卡 all-gather |

## 复现

在已预留的双卡 ROCm 10.1、gfx1201 构建环境运行。使用 Python 3.11+、PyYAML 和 RadeonCPTC 的宿主构建依赖。以下命令从项目根目录运行。`RADIANCE` 是包含固定提交的本地仓库，`DF` 是已准备的 DFlash2 CPTC4 文件，`WORK` 是新的临时工作目录。构建脚本导出独立源码树，先应用已有的 RadeonCPTC 适配，再应用实验补丁，最后执行共享调度函数的 CPU 测试。

```bash
set -euo pipefail
unset FREETOKEN_IQR_CPU_PANEL RADIANCE_HOME
export OMP_NUM_THREADS=12 OPENBLAS_NUM_THREADS=2
p=benchmarks/native_tree
mkdir -p "$WORK"
bash "$p/build.sh" precise "$RADIANCE" "$WORK/precise"
app=$WORK/precise/prefix
for mode in off block auto fused; do
    python3 "$p/run.py" "$mode" "$app" "$DF" "$WORK/R$mode" --precise --length 8192 131072
done
for mode in fused off; do
    python3 "$p/run.py" "$mode" "$app" "$DF" "$WORK/E$mode" --precise --edges
done
for mode in control mirror poison; do
    python3 "$p/run.py" "$mode" "$app" "$DF" "$WORK/E$mode" --precise --context 8192
done
python3 "$p/analyze.py" "$WORK/Roff" "$WORK"/R{block,auto,fused} \
    "$WORK"/E{fused,off,control,mirror,poison} > "$WORK/measurements.json"
python3 "$p/gate.py" "$WORK/measurements.json"
for mode in block auto fused; do
    python3 "$p/compare.py" "$WORK/measurements.json" Roff "R$mode" --require-match
done
python3 "$p/compare.py" "$WORK/measurements.json" Rauto Rfused --require-match
python3 "$p/compare.py" "$WORK/measurements.json" Eoff Efused --require-match
for mode in mirror poison; do
    python3 "$p/compare.py" "$WORK/measurements.json" Econtrol "E$mode" --require-match
done
```

* 所有组用同一份权重。`off` 关闭草稿，`block` 用原有七草稿验证，`auto` 和 `fused` 使用相同树策略。`always` 在可用页边界强制分叉，`chain` 使用树形算子但禁止分叉。
* `control`、`mirror`、`poison` 仅用于诊断。主链保留前三个草稿，其余实验位置用 ID 0 填充。镜像模式把相同续写放进兄弟页并干扰原路径，迫使接受方切换到该页。干扰模式只改动兄弟分支。检查计数器确认镜像命中、干扰未命中。ID 0 也是合法 token，换语料时需重查。
* `--precise` 对同一精度构建的所有组开启相同数学路径。IQR 统一窄矩阵分块，MoE Gate/Up 与 CPTC Down 固定累加顺序，输出头统一 WMMA，QSA 限制 split-KV 分区，GDN 保留共同父状态。部分更改在编译时生效。要做未对齐的消融测试请另建 `tree` 构建并省略 `--precise`。
* 每个新服务先做四条贪心探针、逆序重放、逐 token 对数概率复查。窗口实验关闭前缀缓存，最多生成 256 个 token，允许自然停止。边界实验改变上下文长度并保留相同问题，最多生成 64 个 token。输出摘要覆盖有序 token ID，逐请求比较结束原因，原始日志留在工作目录。
* 合计 Decode 用各请求首 token 后的输出数之和除以解码秒数之和。每轮耗时取服务端 `step_ns_decode` 增量除以 `steps_decode` 增量。此值包含整轮验证和调度。日志每 16 步记录一次累计树计数，含短探针，末尾不足 16 步可能未记录。


## 计时复测

在同一对空闲设备上反转顺序，分别把目录命名为 `V2fused`、`V2auto`、`V2block`，每组只执行 `--length 8192`。将三个结果目录追加到 `analyze.py` 的目录参数中。比较同一轮次内的融合前后步时。比较不同窗口集合时先核对共同请求的输入、输出和停止原因。
