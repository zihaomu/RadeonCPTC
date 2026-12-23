# 在现有 Qwen4 上提前预测 KV 索引

[Phase 5 三级存储](phase-05-tiered-memory.md) · [环境和快照](run.md) · [128K 测量数据](../../benchmarks/results/20261223-kv-lookahead/measurements.json)

这个实验借鉴 [MFlashKV](https://github.com/MiniMax-AI/MFlashKV) 提前发起读请求的思路。在独立 Qwen4 执行器中，提前量、目标层、候选算法和读盘策略可分别调整。**默认关闭。** 现有权重无需重训或转换。目标层始终重新计算真正的 QSA 索引，注意力只使用该结果。预测器可以漏选、误选或完全不选。

## 暂缓的研究方向

**2026-12-23 · 暂缓（Blocked）**。以下三项保留为研究记录，待明确恢复后再开展实现、训练或实验。现有固定提前量、预测器接口和 128K 实测结果保持不变。

| 方向 | 研究设想 | 状态 |
|---|---|---|
| 残差外推 | 利用相邻主干层隐藏状态的差值，外推目标层的隐藏状态，再预测 KV 索引。 | 暂缓 |
| 逐层线性预测头 | 冻结全部原始模型权重，为每个 QSA 层单独训练一个轻量线性预测头。 | 暂缓 |
| 动态提前量 | 根据各 QSA 层的预测能力，分别选择提前 0、1、2 或 3 层。0 表示该层关闭提前预测。 | 暂缓 |

## 怎样拿到提前两层的索引

层号从 0 开始，距离按主干层计算。Qwen4-35B-A3B 共 40 层，QSA 位于 3、7、11、15、19、23、27、31、35、39 层。提前两层时，在第 5 层入口就能取得第 7 层的**候选**组号，然后执行第 5、6 层。第 7 层才会给出真实组号。第 1 层的预测点放在 PLE 之后。

1. 用 `--kv-lookahead 2` 打开观测。常驻模式和分页模式都默认只统计索引。先按层比较召回率和预测用时。
2. 用 `--kv-targets 23,31,35` 限制目标层。省略时选择所有有对应来源层的 QSA 层。目标 3 无法提前 4 层，显式指定此组合会报错。
3. 在分页脚本中加 `--kv-lookahead-mode prefetch`，让预测真正触发主机预读。关闭整个实验时，去掉这些选项或只传 `--kv-lookahead 0`。

| 选项 | 默认 | 含义 |
|---|---|---|
| `--kv-lookahead` | 0 | 0 关闭，1 至 39 表示提前的主干层数 |
| `--kv-predictor` | `project` | 用目标层现有投影处理较早层的残差。`recent` 取最近的历史组作为对照 |
| `--kv-targets` | 全部可达层 | 逗号分隔的 QSA 层号 |
| `--kv-lookahead-topk` | 512 | 每次给出 1 至 512 个候选的上限。模型的真实选择仍为 512 组 |
| `--kv-index-trace` | 关闭 | 指定待创建的 JSONL 文件，每条记录含位置、批内行号、来源层、目标层、候选和实际组号、主机计时 |
| `--kv-lookahead-mode` | `shadow` | 仅分页脚本提供此开关。`shadow` 保留按需读，`prefetch` 允许额外预读 |
| `--kv-prefetch-pages` | 4 | 仅分页脚本使用。每行每目标层最多提交的页数 |

`project` 对较早的残差应用目标层的 HC 读出和 QSA 查询投影，做归一化与 RoPE，再同该目标层已提交的历史索引键算分。四个查询头分别经过 ReLU 后求和，同分按组号升序取候选。每个组号 g 对应从 4g 到 4g+3 的四个 token。预测只能访问历史中已经封口的组。当前 token 可能刚好凑齐一个新组，这个组只对目标层可见，统计召回率时照常计入分母。

只有单行增量计算且完整组数超过 512 时才预测。短上下文、批内多 token 的分块和多 token 推测验证跳过。各行的候选按目标层和批内行号隔离，仅在这一次模型调用中有效。暂停、分叉和恢复沿用原来的快照。

## 用同一个快照比较方案

先依照[运行说明](run.md)构建原生库，设置 MODEL、TOKENIZER、PYTHONPATH 和 RCPTC_HIP_LIB。下列首条模型命令只需执行一次。已有相同配置的 128K 快照时可复用其 CODE 目录。

```bash
CODE=$(mktemp -d)
python3 benchmarks/native_session.py base "$MODEL" "$TOKENIZER" "$CODE" \
  --task code --limit 32 --uniform --capture

python3 benchmarks/native_lookahead.py "$MODEL" "$TOKENIZER" "$CODE" \
  --uniform --limit 32 --distances 1 2 3

python3 benchmarks/native_paging.py "$MODEL" "$TOKENIZER" "$CODE" \
  --uniform --limit 8 --pool-mib 8 --kv-lookahead 2 --kv-predictor project \
  --kv-lookahead-mode shadow --kv-index-trace "$CODE/two-layers.jsonl"

python3 benchmarks/native_paging.py "$MODEL" "$TOKENIZER" "$CODE" \
  --uniform --limit 8 --pool-mib 8 --kv-lookahead 2 --kv-predictor project \
  --kv-lookahead-mode prefetch --kv-prefetch-pages 4
```

常驻扫描脚本依次测试关闭、最近组对照和指定的提前量。分页脚本依次测试全常驻、精确按需读和选定模式。未指定跨层预测时，第三项沿用原有的同层下一页预读。两个脚本都检查续写 token ID 和每一步的全部 logits。索引日志可能泄露会话访问模式，只在私有目录新建，已有同名文件时拒绝覆盖。计时建议关闭日志。

普通文本 CLI 也可采集候选。在 PROMPT 中提供超过 2K token 的文本，生成至少两枚 token。

```bash
python3 -m rcptc_native "$MODEL" "$TOKENIZER" "$PROMPT" --uniform --max-new 8 \
  --kv-lookahead 2 --kv-targets 3,7,39 --kv-lookahead-topk 128
```

## 接入自己的预测器

[Lookahead 接口](../../python/rcptc_native/lookahead.py)接受 Python 函数。下例以最近组策略演示接口。通过 `on_predict` 在来源层接收结果，通过 `trace` 在目标层取到两组索引做对照。两个回调都同步执行，耗时操作会影响测试。

```python
from rcptc_native.lookahead import Lookahead
from rcptc_native.model import Qwen4

def predict(q):
    # q.hidden [1, 4, 2048] 和 q.keys [历史完整组数, 128] 是独立张量。
    # 可按 q.source、q.target、q.position 选择预测算法。
    return range(len(q.keys) - 1, len(q.keys) - q.count - 1, -1)

early, observed = [], []
experiment = Lookahead(2, targets=(7, 23), predictor=predict, topk=512,
                       on_predict=lambda **event: early.append(event),
                       trace=observed.append)
model = Qwen4(model_path, lookahead=experiment)
state = model.step({}, prompt_ids)
state = model.step(state, [int(state['logits'].argmax())])
print(experiment.summary())
```

函数返回按优先级排列的整数序列或一维整数张量。组号须唯一，范围从 0 到 `len(q.keys)-1`，数量不超过 `q.count`。空序列表示本次放弃。回传未来索引、重复索引或超预算会报错。来源层回调收到 `row, source, target, position, groups`。目标层记录的 `predicted` 和 `actual` 可按同一行、同一位置、同一目标层配对。批内行号只标识当前一次调用。

## 如何判断预读是否值得

- **组召回率**取预测和真实集合的交集大小除以实际选中总数。精确率的分母是预测总数。`exact_sets` 只计算两组集合完全相同的次数。均值很高也可能没有一次完全相同。
- **时间**由主机单调时钟记录。`mean_prediction_ms` 从进入预测到 CPU 取得候选，含等待前序 GPU 工作。`mean_lead_ms` 从候选可见到真实索引可见，包含主机调度和同步。可供文件读取的实际时间还要扣除回调、选页和提交开销。
- **页就绪**统计目标层开始收集时已在主存完成读取且后来用到的页。此时仍需拷贝到 GPU。按排名合并重复页，跨页组可对应两页。GPU 保留池与主机预读有效载荷分别受 `--pool-mib` 限制。序列化缓冲、瞬时工作区和操作系统页缓存另计。
- **缺失处理**由目标层精确读取遗漏页。预读失败时按需重试，读取和校验再次失败会报错。预测页只有实际使用后才进入 GPU 缓存。结束或异常时取消未开始的读，等待已开始的读并释放临时资源。

```bash
python3 tests/native_lookahead.py
python3 tests/native_lookahead_gpu.py
```

第一项只需 CPU 版 PyTorch 和 safetensors。第二项需要前述 ROCm 环境和权重，检查混合批次、自定义预测器隔离、回调时序和完整 logits。

## 128K 初测 · 2026-12-23

[实现提交](https://github.com/zihaomu/RadeonCPTC/commit/d4a13b2f63befa167b1e8d87b8bc90d5693163d5) 在单张 Radeon AI PRO R9700 上运行独立 Qwen4-35B-A3B，CPTC4 Down、MAD Gate-Up、i4r KV、TP1、Batch 1、关闭推测解码、开启 `--uniform`。固定一个重复项目说明加代码问题的 128K 快照。下表统计恢复后的 32 步续写，每种方案有 320 次 QSA 选择。时间不含模型加载和快照恢复。

| 方案 | 组召回率 | 每次预测耗时 | 平均提前时间 | 32 步续写 |
|---|---:|---:|---:|---:|
| 关闭 | — | — | — | 3.29 s |
| 最近 512 组 | 3.74% | 0.05 ms | 5.27 ms | 3.45 s |
| 目标层投影，提前 1 层 | 73.90% | 0.89 ms | 5.37 ms | 3.74 s |
| 目标层投影，提前 2 层 | 63.95% | 0.89 ms | 7.08 ms | 3.88 s |
| 目标层投影，提前 3 层 | 58.85% | 0.89 ms | 8.64 ms | 3.70 s |

提前两层预测命中 104,771 / 163,840 个组，**320 次中没有一次完整匹配真实集合**。各设置续写 ID 和 logits 逐项一致，因为预测只提供读盘提示。若让预测直接决定注意力范围，还需独立评估质量。

| 目标层 | 3 | 7 | 11 | 15 | 19 | 23 | 27 | 31 | 35 | 39 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 提前两层召回率 | 33.4% | 17.8% | 70.8% | 53.5% | 76.2% | 80.1% | 73.3% | 82.2% | 82.6% | 69.6% |

在该样本上，第 23、31、35 层的召回率均超过 80%。单一重复文本不足以确定适用于其他输入的层名单。

### 分页验证

另取同一快照的前 8 步，使用 8 MiB GPU 页池、每次最多预读 4 页。先用全常驻路径预热文件缓存。三次运行均核对每一步的全部 logits，结果与全常驻相同。前两次打开 JSONL 索引记录，最后一次关闭日志并分别记录预测与提前时间。

| 运行 | 全常驻 | 精确按需读 | 提前两层预读 |
|---|---:|---:|---:|
| 1 | 0.813 s | 4.234 s | 4.973 s |
| 2 | 0.886 s | 4.316 s | 4.298 s |
| 3 | 0.835 s | 4.155 s | 4.242 s |

最后一轮，80 次 QSA 选择的组召回率为 61.74%。每次预测平均 0.99 ms，从候选可见到真实组号可见平均 8.15 ms。320 个预读页中有 311 个在收集开始前就绪且用到，剩余 9 个浪费 9.14 MiB 有效载荷。按全部 3,768 次 GPU 页缺失计算，预读只覆盖 8.25%。其余页仍走按需读取，已就绪页仍需主机到 GPU 传输。

目前未观察到稳定加速。读字节为应用读取的对象大小，包含文件头。这里没有清空系统页缓存，也没有测量物理 NVMe 延迟、读放大或尾延迟。默认保持关闭。
