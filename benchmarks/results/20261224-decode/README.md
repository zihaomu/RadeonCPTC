# Direct 的 HC、QSA 与双卡词表优化 · 2026-12-24

[执行细节](../../../docs/native-engine/direct.md) · [部署](../../../docs/native-engine/service.md) · [单卡](tp1.json) · [双卡首轮](tp2.json) · [双卡反序复测](repeat.json) · [双卡 MTP3](spec.json) · [合并统计](pooled.json)

**双卡关闭推测的 Decode 配对中位数变化为 +7.3%。** 首轮 ABBA 为 +8.2%，反序 BAAB 为 +6.3%。两轮 28 对中有 24 对加快，两轮中间 26 个倍率分布在 0.90 到 1.48 倍之间。合并中位数达到本机预设的 5% 目标。仅对本机固定输入成立。长输入等待时间的主要改善来自 Prefill。此次没有更换权重或 KV 格式，也没有修改调度策略、MTP 接受规则或默认草稿深度。

## 固定输出 96 token 的热请求

绝对值为各版热请求中位数，箭头从 A 指向 B。Prefill 与 Decode 单位为 tok/s，时间单位为秒。最快一次或某一长度的结果均不用于代替整体配对统计。

| 模式 | 输入 | 对数 | Prefill | Decode | 引擎总时间 | 配对 Decode 变化 | 变快对数 |
|---|---:|---:|---:|---:|---:|---:|---:|
| TP1 图 | 128 | 6 | 578 → 580 | 43.86 → 45.77 | 2.39 → 2.30 | +4.6% | 4 / 6 |
| TP1 图 | 2,112 | 4 | 1,422 → 1,536 | 42.83 → 45.19 | 3.71 → 3.47 | +5.7% | 3 / 4 |
| TP1 图 | 8K | 4 | 1,522 → 1,793 | 41.69 → 44.57 | 7.66 → 6.69 | +5.6% | 4 / 4 |
| TP2 | 128 | 12 | 2,008 → 2,016 | 52.05 → 55.98 | 1.89 → 1.76 | +7.3% | 12 / 12 |
| TP2 | 2,112 | 8 | 2,859 → 3,429 | 51.18 → 52.83 | 2.60 → 2.41 | +3.0% | 5 / 8 |
| TP2 | 8K | 8 | 2,473 → 3,268 | 49.51 → 54.65 | 5.23 → 4.28 | +9.7% | 7 / 8 |
| TP2 MTP3 | 128 | 6 | 1,660 → 2,005 | 82.96 → 92.20 | 1.23 → 1.09 | +7.5% | 5 / 6 |
| TP2 MTP3 | 2,112 | 4 | 2,142 → 3,425 | 72.02 → 90.92 | 2.31 → 1.66 | +24.7% | 4 / 4 |
| TP2 MTP3 | 8K | 4 | 1,998 → 3,237 | 83.99 → 88.88 | 5.41 → 3.60 | +7.9% | 3 / 4 |

首轮 TP2 贪心 2,112 token 的配对变化为 −0.3%。两条后启动进程都出现慢样本。双卡 MTP3 的 8K 原版有一次 Prefill 耗时 9.03 秒。所有测量均计入对应分组，无法把这类波动完全归因于内核。关闭和开启 MTP 的样本来自不同时间段。

单卡、双卡贪心与双卡 MTP3 三组全长度的 Decode 配对中位数改善分别为 5.5%、7.3%、11.8%。在双卡贪心 8K 的 8 对中，Prefill 全部变快，配对中位数提升 32.4%。

## 8K 和 128K 的 Rust 单槽复测

[逐请求结果](window.json)使用相同的 Rust 服务 ID 入口、TP2、MTP3、133120 个位置、最多 192 个输出。加载后依次运行 8K 代码、8K 回执、8K 重复代码、128K 代码。表内取重复代码和最后一条长输入，均为单次观测。

| 输入 | 版本 | Prefill | Decode | 首 token | 引擎总时间 | 接受 / 提案 |
|---|---|---:|---:|---:|---:|---:|
| 8K | A | 2.46K tok/s | 92.59 tok/s | 3.32 s | 4.71 s | 79 / 150 |
| 8K | B | 3.25K tok/s | 94.28 tok/s | 2.52 s | 3.88 s | 79 / 150 |
| 128K | A | 2.00K tok/s | 70.69 tok/s | 65.60 s | 68.30 s | 125 / 198 |
| 128K | B | 2.78K tok/s | 100.43 tok/s | 47.16 s | 49.06 s | 125 / 198 |

128K 这次少等了 19.23 秒，其中 18.43 秒来自首 token 之前。仅有一对长输入。A 在这条请求的 Decode 低于[上一轮的 85.94 tok/s](../20261224-direct-parallel/README.md)，因此不能把这次 70.69 到 100.43 的变化外推到其他任务或作为稳定增幅。

每版 4 条共 458 个输出 ID，全部与此前的单卡贪心参考一致。代码题生成了所需函数，8K 在 129 枚时正常结束，128K 解释达到 192 枚上限。8K 回执命中。两版合计接受数均为 288 / 507。两端的 KV 预算都是 520 页，每页 256 个位置。没有分配更多 KV 页。

## HTTP 流式请求

[可复测脚本](../../service_chat.py)使用标准非思考聊天模板。先在同一对卡上关闭推测，取得 CLI 的贪心参照，再用同一版执行器启动单槽 TP2 MTP3 服务。本机客户端从发起 HTTP 请求计时，首段只认有内容的 SSE 事件，结束取 `[DONE]`。[三个请求](sse-tp2.json)都输出了加法函数，可见文本和停止原因与参照相同，均达到 192 token 上限。

| 实际输入 | 首段可见文本 | 收到结束事件 | 内容事件数 |
|---|---:|---:|---:|
| 128 token，首个请求 | 0.55 s | 2.93 s | 192 |
| 8K | 2.54 s | 5.21 s | 192 |
| 128K | 47.22 s | 49.76 s | 192 |

每个长度只测一次。使用与[前一次流式测试](../20261224-service/chat.json)相同的输入摘要。此前用单卡关闭推测，本次同时改变了卡数、内核和草稿深度，不能据此归因到某一项。聊天模板与直接输入 ID 的代码题也不同，无法通过两张表相减来估算调度开销。SSE 按可解码的文本发送，一个事件可能包含多枚 token。

## 比较方法

- 模型为 Qwen4-35B-A3B，路由专家 Down 用 CPTC4，Gate/Up 用 MAD。i4r KV、BF16 QSA 索引、512 token 分块、贪心、单槽。模型、分词器、ROCm 10.1 镜像标识与[独立服务报告](../20261224-service/README.md)一致。R9700 32 GiB，gfx1201。TP2 固定同一对物理卡和顺序，双流显式提交。TP1 计时用首卡和 HIP Graph，同时在第二张卡做单卡功能验证。主机还有其他负载。
- A 使用 [3979e5d](https://github.com/zihaomu/RadeonCPTC/commit/3979e5d) 的安装版，与 [fd6575a](https://github.com/zihaomu/RadeonCPTC/commit/fd6575a) 的执行代码一致。B 使用 [6bc531e](https://github.com/zihaomu/RadeonCPTC/commit/6bc531e) 的执行代码。两版 `librcptc_direct.so` 的 SHA-256 分别为 `ab3006908788166ee0bc039149cac344cc94ed2d76cb593fe66fa8e6c63b5c9b` 和 `f6aaf6e4a4fd99d2925eade2652ebd13f0ca96189e4cdda93fe31b3c8937bc12`。
- 预设目标为双卡关闭推测的热请求配对 Decode 中位数至少提升 5%，输出 ID、停止原因、相同草稿深度的接受数和 KV 布局不变。首两次 A/A 热请求 Decode 中位数为 52.40 和 50.77 tok/s，相差约 3.1%，低于预设的 4% 初筛线。共享主机后续有更大波动，因此追加 BAAB 并保留原始慢样本。
- [固定夹具](../../direct_decode.py)先预热一次 128 token 的代码题，再按 128、2112、128、2112、128、8192、8192 的顺序测 7 次，输出均为 96 token。输入 ID 文件 SHA-256 为 `f659c559fb36e0ab67dabf4d11ff971daef23e96d1402e5751d0f2289707f11b`。预热参与正确性检查。每组四次独立进程，按相邻进程内相同序号配对。重复同一问题有助于计时，却无法代表不同任务的接受率。
- Prefill 从模型就绪后执行请求到首次采样，Decode 从第二枚 token 开始，速率为 95 除以后段耗时。引擎总时间为两段相加，单独的 SSE 计时包括请求处理、分词和本机传输。倍率对速度取 B/A，对用时取 A/B。先求每对的倍率再取中位数，与两组绝对中位数相除有差异。JSON 中的 `inner_range` 列出第二小和第二大值，只用来描述波动。每个进程的 7 次计时来自同一启动，不能当作 7 次独立启动。

## 单项诊断

[单项测量](probes.json)在同一双卡上依次运行。每个变体仅启动一次，以 8K 两条热请求的中位数帮助选取组合。单项数字不能相加。带事件的诊断版轮流抽样 40 层中的 4 层，热请求 Decode 中位数降到 48.81 tok/s。正式对照关闭这些事件。

| 变体 | 8K Prefill，tok/s | 8K Decode，tok/s | 决定 |
|---|---:|---:|---|
| a2，原版复测 | 2,533 | 52.11 | 单项参照 |
| hc，HC 投影与激活合并 | 2,470 | 55.93 | 进入组合版。40 层主干每次单步前向少 160 次内核启动 |
| qsa，按查询头共享 i4r K/V 解码 | 3,284 | 52.43 | 进入组合版。主要收益在 Prefill |
| vocab，词表就地归约 | 2,437 | 50.97 | 进入组合版以减少回传。未观测到独立提速 |
| inline，直接读写对端专家数据 | 2,497 | 52.85 | 变化与重复测试波动相当，未合入 |

**跨卡流量**　词表回传从每位置 248,320 字节缩小到 8 字节。隐藏状态仍要发送 4,096 字节。含首次预热的 8 个请求中，整个 TP2 贪心流程的显式传输从 40,758,222,848 降到 40,567,519,232 字节，约少 0.47%，跨卡投影仍有 65,248 次。MTP3 的对应传输从 41,860,405,248 降到 41,336,963,552 字节，投影仍有 29,854 次。词表减少的字节数有限，后续需要按专家通信和同步分别计时。

**QSA**　单独测 128K 历史、512 行查询的合成内核，用同一设备 HIP 事件计时，取 4 组最小值。K 按 8 个查询头复用后为 2.82 ms，原来为 8.36 ms。V 从 4 头改为 8 头后从 1.85 降到 1.37 ms，但单行从 14.76 增至 15.41 微秒，因此不足 4 行时保留 4 头。索引键使用向量读取并供 8 行查询复用，从 3.49 降到 0.77 ms。实测包含完整模型时以配对结果为准。索引计算仍在目标层执行，未启用提前预测，也未改变 KV 精度、页面格式或可见范围。

[GPU 回归](../../../tests/direct_gpu.hip)检查 1–4 行 HC、跨分片并列分数、词表末列和非有限最大值、分头共享 K/V，以及稀疏切换、跨页、乱序页映射和不足 8 行的索引尾块。索引分数与 CPU FP32 逐项乘加参照逐值核对。

## 正确性和服务回归

- 四组各 4 次启动，每次 8 条，共 128 条 CLI 结果。输出 ID 和停止原因跨组与固定贪心对照一致，同深度的提案、接受和轮数一致。四种模式的逐条摘要与配对计算由[便携测试](../../../tests/direct_score.py)核验。
- [单卡、双卡各四种深度](matrix.json)使用新的 Rust 进程，每种 11 条短请求、238 个输出 ID，都与单卡贪心对齐。单卡和双卡的 MTP1、MTP2、MTP3 分别接受 99 / 132、113 / 214、121 / 291 个草稿。[任务判定](tasks.json)核对回执、算术、城市名和长输入代码。固定样本上的 ID 对齐无法保证其他提示的答案质量。
- [GPU 单元测试](../../../tests/direct_gpu.hip)、27 项 CTest、带模型 C ABI 检查和丢失第二张卡完成信号的注入测试通过。故障测试检查出错后不提交输出，未模拟物理掉卡和设备复位。
- 单卡四槽与双卡双槽均通过 [HTTP 检查](../../../tests/service_http.py)，包含普通响应与 SSE 的文本对齐、无效参数、并发和取消。多槽测试关闭 MTP。单卡从重新解压的安装目录启动，另测 [8K 快照、跨进程恢复、三路分支和回滚](../../../tests/service_state.py)。

## 下一步

优先测 GDN、路由专家和跨流等待的逐层时间，拆出小消息同步和第二张卡空闲的部分。扩大问题集，并给 128K 增加多轮逆序配对。服务端补多请求到达时的首段延迟和长尾。现有结果不覆盖多槽 MTP、双卡图捕获、DFlash2 或近 1M 窗口。

## 复测

使用两个独立构建目录，按[服务构建步骤](../../../docs/native-engine/service.md#构建)分别从 A 和 B 的提交安装。以下命令从当前仓库根目录运行。设置 `BASE`、`NEW` 为两个安装前缀，`MODEL`、`TOKENIZER` 为同一份模型和分词器。需要 Python 的 tokenizers，实测为 0.23.3。先用 `HIP_VISIBLE_DEVICES` 指定一对空闲且双向 P2P 可用的卡，TP1 时只指定第一张卡。每组测试单独启动，避免复用上一版的共享库。

```bash
set -eu
export PYTHONPATH="$PWD/python"
B="$PWD/out/replay"
mkdir -p "$B"
python3 benchmarks/direct_decode.py prepare "$TOKENIZER" "$B/perf.ids"
python3 benchmarks/direct_parallel.py prepare "$TOKENIZER" "$B"

paired_decode() {
    local mode=$1 depth=$2 name prefix
    shift 2
    local -a score=(--mtp "$depth")
    if [[ $mode == tp1 ]]; then score+=(--graph); fi
    for name in a0 b0 b1 a1; do
        prefix=$NEW
        if [[ $name == a* ]]; then prefix=$BASE; fi
        "$prefix/bin/rcptc-direct" "$MODEL" --context 16384 --chunk 512 \
            --bf16-index --max-new 96 --mtp "$depth" "$@" \
            < "$B/perf.ids" > "$B/$mode-$name.jsonl"
    done
    python3 benchmarks/direct_decode.py score "$B" "$B/perf.ids" \
        "$mode-a0" "$mode-b0" "$mode-b1" "$mode-a1" "${score[@]}" > "$B/$mode.json"
}
paired_decode tp2 0 --tp 2
paired_decode spec 3 --tp 2

for name in b0 a0 a1 b1; do
    prefix=$NEW
    if [[ $name == a* ]]; then prefix=$BASE; fi
    "$prefix/bin/rcptc-direct" "$MODEL" --tp 2 --bf16-index --context 16384 --chunk 512 \
        --max-new 96 < "$B/perf.ids" > "$B/repeat-$name.jsonl"
done
python3 benchmarks/direct_decode.py score "$B" "$B/perf.ids" \
    repeat-b0 repeat-a0 repeat-a1 repeat-b1 --baab > "$B/repeat.json"

for variant in base optimized; do
    prefix=$NEW
    if [[ $variant == base ]]; then prefix=$BASE; fi
    "$prefix/bin/rcptc-service" --model "$MODEL" --tp 2 --mtp 3 --bf16-index \
        --context 133120 --chunk 512 --max-new 192 \
        < "$B/scale.txt" > "$B/window-$variant.jsonl"
done
python3 benchmarks/service_chat.py "$NEW" "$MODEL" "$TOKENIZER" --tp 2 --mtp 3 \
    > "$B/sse-tp2.json"

# 单卡复测时只保留首个可见设备。
export HIP_VISIBLE_DEVICES="${HIP_VISIBLE_DEVICES%%,*}"
paired_decode tp1 0 --graph
```

短请求矩阵用 `check.txt` 和 `--max-new 32`，分别选择单卡 `--tp 1 --graph`、双卡 `--tp 2`，两组都遍历 `--mtp 0` 到 `--mtp 3`。用 [compare](../../direct_parallel.py) 对同一组的每条回答比较 ID、停止原因和计数。对外发布的逐请求文件只保留时长、计数和摘要。输出 ID 摘要按 Python 默认 `json.dumps(ids)` 编码为 UTF-8 后取 SHA-256。
