# RadeonCPTC 独立服务实测 · 2026-12-24

[安装和接口](../../../docs/native-engine/service.md) · [M1–M8 实现提交](../../../docs/native-engine/rust-control-plane.md#实施顺序) · [逐请求测量](measurements.json) · [同卡配对](pairs.json) · [在线与资源记录](service.json) · [重启测量](restore.json)

**本机初版通过了限定配置的运行验证。** Rust + Tokio 可直接调用 C++ Direct 和 HIP。两槽服务中，短请求在 8K 请求完成预填充前收到首段文本。128K 会话进程退出后可恢复，三条分支与三次独立重算输出相同。客户端并发从 1 提升到 4 时吞吐提高约 17%，消息间隔的长尾也明显增加。现有集成版仍可独立启动。

## 验收范围

| 项目 | 已验证 | 仍有边界 |
|---|---|---|
| M1 · 共用执行器 | 原 CLI、新 CLI、Rust 各运行相同请求。每个入口的 11 条短请求共输出 238 个 ID，4 条长请求共输出 458 个 ID。逐请求核对全部 ID 和停止原因。C 调用方检查状态码、旧句柄、游标、重复槽位和容量 | 旧 CLI 记录整条应答，没有逐步 logits |
| M2 · Rust 驱动 | 同步批次调用，工作线程独占执行器。模拟迟到完成和慢消费者。单槽、队列 1 实卡返回 429，两个客户端断开后 0.61 秒内完成下一请求 | 该时间包含新请求推理。只有已准入的取消计入设备退役 |
| M3 · HTTP | 逐请求核对 Python 模板长度、普通 JSON 与 SSE 内容和停止原因，含中文、特殊符号、拒绝参数与断连 | 文本子集、贪心，未提供公网鉴权、工具或多模态 |
| M4 · 连续批处理 | TP1 实测 2、4 槽，TP2 实测 2 槽。真实合批 Decode 共享稠密和专家前向 | Prefill 分块轮转。无服务等级与硬实时保证 |
| M5 · 恢复 | 128K 跨进程恢复，历史重算 0。256 token 页附近另做检查。校验和错误、截断、重复命名和不兼容身份均拒绝 | 兼容的同模型、同访问域与同数学路径。追加后缀时另查分块 |
| M6 · 分层与分支 | 文件、RAM 和 GPU 页之间恢复，三分支、子快照、取消与回滚 | 显式保存暂停会话。没有运行中逐层换入，也未使用提前选择 KV 的预测器 |
| M7 · 双卡 | TP2 关闭推测时双槽服务。单槽 MTP0–3 核对接受、修正、EOS 和输出。真实双卡步骤结束时注入第二卡确认丢失，未发布该批结果，后续执行返回致命错误 | 故障注入没有重置实体设备。注意力及递归仍在主卡。TP2 Graph、多槽 MTP、DFlash2 和动态量化保持关闭 |
| M8 · 独立安装 | 从 Git 归档在 ROCm 容器新目录构建，校验安装依赖、移动目录、混合负载及重启。OpenMP 开关各 18/18，含 HIP 的 CTest 27/27，Rust 4/4 和 Clippy 通过 | 同一台机器。未做第二台物理主机复验、断电恢复和长时间生产压力测试。没有改动旧服务命令 |

## 实验条件

- Qwen4-35B-A3B，路由专家 Down 为 CPTC4，Gate/Up 为 MAD，i4r KV，BF16 QSA 索引，贪心，默认 512 token 分块。模型 SHA-256 为 `b5f2c17e681020c5d3ca88e9cfd86eee15b0bd9f24d832680a9359877d6c40be`。本次使用的分词器 SHA-256 为 `acfb8b5f1aefe5b6705cb33f4bd82e0525efcd6c26658f26a15397696983262e`。这些摘要仅标记夹具。
- Radeon AI PRO R9700 32 GiB，gfx1201，ROCm 10.1，Rust 1.90。容器镜像 ID 为 `sha256:81ecc42c4215f48f19da0afd96deff692ee6da6799c907a3172d5dbc967d4298`。TP1 Graph，TP2 显式流，除特别说明外单槽、MTP0。不同实验可能在不同卡上同时运行，配对对照固定同一块卡。
- 旧入口取自拆分前版本。控制层配对固定 [M1 库和 CLI](https://github.com/zihaomu/RadeonCPTC/commit/d92530f) 与 [M2 驱动](https://github.com/zihaomu/RadeonCPTC/commit/ac7b565)。[M8](https://github.com/zihaomu/RadeonCPTC/commit/9a500d1) 测在线负载，后续[分块修正](https://github.com/zihaomu/RadeonCPTC/commit/bf32d56)与[调度跟踪版](https://github.com/zihaomu/RadeonCPTC/commit/3979e5d)复测分支、长输入、调度和安装。未上传模型、原始提示或生成内容。

[CI 记录](https://github.com/zihaomu/RadeonCPTC/actions/runs/51547666546)覆盖 Rust 与两组便携构建。涉及模型与设备的用例在本机独立运行。

## M1–M2 · 同卡开销

模型加载一次，每次启动预热 128 token，再交替发送 5 组 8K、128K 代码题。顺序为 CLI、Rust、Rust、CLI。前两次和后两次按组内序号配对，每档 10 对，属于同一提示和两组启动的重复测量。首尾两次 CLI 提供同卡波动参考，未在四次启动之前另外做两次同卡空白对照。

计时从执行器准入到最后一次采样，包含轮间调度，不包括模型加载、入口等待、分词和网络。Prefill 包含首枚输出，Decode 用剩余输出数除以后续耗时。倍率是逐对 Rust / CLI 的中位数，括号取排序后第 2 至第 9 个值，只描述波动。吞吐倍率越高越好，耗时倍率越低越好。

| 输入 | Prefill 倍率 | Decode 倍率 | 引擎耗时倍率 |
|---|---:|---:|---:|
| 8K | 1.0024 (0.9856–1.0081) | 0.9980 (0.9832–1.0103) | 1.0002 (0.9945–1.0126) |
| 128K | 0.9981 (0.9960–1.0088) | 0.9989 (0.9925–1.0024) | 1.0020 (0.9916–1.0039) |

40 条计时请求各自与相同提示的对照输出及停止原因一致。两档的速度比中位数均达到 0.98，耗时比中位数均低于 1.02。该结论限本次同卡、单槽、固定输入的引擎时间。

| 输入 | CLI Prefill | Rust Prefill | CLI Decode | Rust Decode |
|---|---:|---:|---:|---:|
| 8K | 1513.41 | 1521.23 | 42.38 | 42.25 |
| 128K | 1355.56 | 1355.43 | 40.91 | 40.86 |

上表分别取每个程序 10 条测量的中位数，单位为 tok/s。先取中位数再相除与逐对取比值略有差异。安装版开启和关闭 Graph 的 255、256、257 token、8K 与 128K 回归也逐 ID 通过。8K 回执题命中，8K 与 128K 代码题通过加法函数语法检查。128K 触及 192 枚输出上限。语法检查不代表通过通用能力评测。

## M3–M4 · 实际在线行为

TP1，4 槽，16K 共享容量。用 [SSE 客户端](../../service_load.py) 测 4 种提示长度，每种每档 6 次，每请求最多 24 个输出。72/72 次与串行对照的文本摘要和停止原因一致。首段按第一段非空内容计，跳过角色事件。间隔按相邻可见 SSE 消息计。延迟单位为毫秒，每格依次为 P50、P95、P99。每档 24 个请求，首段与总时长的 P99 相当于本组最大值。

| 并发 | 请求/秒 | 首段 | 消息间隔 | 完成 |
|---:|---:|---:|---:|---:|
| 1 | 1.054 | 208 / 1065 / 1068 | 22.8 / 23.4 / 46.7 | 736 / 1603 / 1605 |
| 2 | 1.147 | 318 / 1203 / 1484 | 37.2 / 245.8 / 281.7 | 1421 / 2240 / 2403 |
| 4 | 1.237 | 370 / 1366 / 1915 | 62.6 / 310.2 / 505.5 | 3127 / 3378 / 4042 |

**调度诊断另跑。** 两槽的 8K 请求完成首个 512 token 块后加入 128 token 请求，短请求 0.641 秒收到首段。此时断开长请求，257.5 ms 后工作线程完成退役，随后补入的 2K 请求在断开后 2.46 秒完成。第二轮保留长请求并连续提交三个短请求，长请求也完整结束，所有未取消结果与串行一致。混合测试共 29 次准入，完成 27 次、取消 2 次，79 轮由两个请求共用一次 Decode。最长准入等待 250.5 ms。取消可能等待当前分块完成。

四槽单独打开跟踪，记录到 650 轮 Decode，其中 1、2、3、4 请求各占 485、94、37、34 轮，另有 87 个 Prefill 块。最大排队时间 236.4 ms。按 100 ms 间隔从设备计数器采样，该次整卡显存峰值约 24.86 GiB。跟踪的同步调用时长包含设备工作，不能用于拆算纯 FFI 或 GPU 空转成本。

### 安装包的真实聊天请求

在另一目录解压由 [3979e5d](https://github.com/zihaomu/RadeonCPTC/commit/3979e5d) 构建的安装包，先运行 CLI 再单独启动服务。客户端计时从本机发送请求到首段可见文本与 SSE 结束，包括分词、排队和传输。每档一条，均达到 192 token 上限。使用标准非思考模板，提示与 M2 的历史模板不同，不能直接把两表相减当作 HTTP 开销。CLI 输出经解码后与全部流式文本和结束原因一致。[原始汇总](chat.json)

| 输入 | CLI 输出 token | 首段 | 收到结束标记 | 加法函数语法 |
|---|---:|---:|---:|---|
| 128 token | 192 | 0.741 s | 5.149 s | 通过 |
| 8K | 192 | 5.357 s | 9.861 s | 通过 |
| 128K | 192 | 96.908 s | 101.652 s | 通过 |

## M5–M6 · 恢复与 Agent

128K 为 131072 个输入 ID。父会话完成 Prefill 时已采样一枚但尚未消费，重启后只消费一次该预测。已保存输出加续写的 8 枚 ID 与连续生成的 9 枚完全相同。以下为同一配置、同一提示的单次记录，时间从收到状态命令计到输出完成，不含进程启动。使用同一台机器的 NVMe，仅读取或逐出本实验自己的快照文件。

| 操作 | 命令总时间 | 查找和读入 | 进程实际盘读 | 历史重算 |
|---|---:|---:|---:|---:|
| 首次 Prefill、采样和持久化 | 98.462 s | — | — | 初次输入 |
| 冷文件恢复并续写 | 0.954 s | 622.4 ms | 832417792 B | 0 |
| 热文件恢复并续写 | 0.870 s | 557.4 ms | 0 B | 0 |
| 进程内 RAM 命中并续写 | 0.227 s | 0.1 ms | 0 B | 0 |
| 同一进程从头运行并生成 9 枚 | 117.246 s | — | — | 128K |

快照 832415175 字节，约 793.9 MiB。写进程、文件恢复进程、RAM 对照进程从启动到就绪各用 27.17、24.96、24.28 秒，含模型加载和内容指纹计算。冷读使用已同步文件的 `POSIX_FADV_DONTNEED`，通过进程 `/proc/PID/io` 的 `read_bytes` 增量确认。热文件仍需复制和校验，RAM 命中直接复用已校验的缓冲。单次记录包含波动，不据此推算固定加速比。另一轮四槽 128K 恢复及分支回归中，整卡显存采样峰值约 25.47 GiB。

**共享收益。** TP1、4 槽、133120 个位置共 520 页。三条分支各在 128K 历史后追加不同的一个 ID，返回长度为 8、8、2，最后一条提前 EOS。恢复对照、回滚、独立从头预填充都对齐。三条各自预留需 1539 页，整页共享后只用 515 页。按每页跨 10 层共 1495040 字节，少占 1024 个逻辑页，约 1.43 GiB。页池预先分配，这些容量可供其他请求使用。每条分支的私有状态和工作区仍单独计费。

**取消隔离。** 8K 父会话上两个独立 HTTP 分支共享 32 页。第一条在位置 8194 退役，第二条与独立计算及回滚后生成相同。取消的子快照没有发布，原名称可安全再次使用。另一组故障测试限制了磁盘配额，没有向真实磁盘写满无关数据。

**分块回归。** 最初把 257 token 快照直接用于追加后缀，三个样本与一次处理 258 token 的首个预测均不同。固定成 257 + 1 时三条都对齐。追加时现在只复用兼容的完整 Prefill 分块。chunk 512 时重算不兼容的前缀，chunk 257 时共享一张完整页并复制尾页，两组各 24 个输出的测试通过。原游标续写两种情况下都直接恢复。未将差异归因到某个特定算子。

## M7 · 推测与双卡

每组 11 条，含重复和提前 EOS。主干输出与固定贪心参考逐 ID 对齐。表内速度只取同一 128 token 提示三次热跑的 Decode 中位数。接受数覆盖全部 11 条。不能据此为其他任务固定草稿深度。

| 草稿深度 | TP1 tok/s | TP2 tok/s | 两种配置各自接受 / 提出 |
|---:|---:|---:|---:|
| 0 | 43.82 | 52.30 | 0 / 0 |
| 1 | 46.31 | 78.30 | 99 / 132 |
| 2 | 40.43 | 75.04 | 113 / 214 |
| 3 | 34.73 | 72.23 | 121 / 291 |

单槽 TP2 MTP3 另通过 HTTP 与 SSE。双槽 TP2 MTP0 的一轮在线回归完成 18 个请求、取消 1 个，最大实际合批数 2，排空后 64 页、两个槽位均可用。[丢失第二卡确认的测试](../../../tests/direct_peer_failure.hip)只在专门构建的测试目标中注入错误。

## 复测

先按[安装说明](../../../docs/native-engine/service.md)设置 `MODEL`、`TOKENIZER` 和 `PREFIX`。以下在项目根目录运行。各轮独占相应 GPU，保留完整安装目录。生成测试提示需要 Python 和匹配的 tokenizers。

```bash
export PYTHONPATH="$PWD/python"
export PATH="$PREFIX/bin:$PATH"
export HIP_VISIBLE_DEVICES=0
mkdir -p out/service
python3 benchmarks/direct_parallel.py prepare "$TOKENIZER" out/service
head -n 1 out/service/check.txt > out/service/paired.ids
for i in 1 2 3 4 5; do
  sed -n '1p;4p' out/service/scale.txt >> out/service/paired.ids
done
tail -n 1 out/service/scale.txt > out/service/long.ids
head -n 1 out/service/scale.txt > out/service/eight.ids

# 在当前安装版本复跑。同版本 CLI 和 Rust 使用相同动态库。
flags=(--context 133120 --chunk 512 --max-new 192 --graph --bf16-index)
for name in a1 b1 b2 a2; do
  if [[ $name == a* ]]; then
    rcptc-direct "$MODEL" "${flags[@]}" < out/service/paired.ids > "out/service/$name.jsonl"
  else
    rcptc-service --model "$MODEL" "${flags[@]}" < out/service/paired.ids > "out/service/$name.jsonl"
  fi
done
python3 benchmarks/service_pairs.py out/service
python3 benchmarks/service_chat.py "$PREFIX" "$MODEL" "$TOKENIZER"
python3 tests/service_state.py "$PREFIX/bin/rcptc-service" "$MODEL" out/service/long.ids --tmp out/service
python3 benchmarks/service_restore.py "$PREFIX/bin/rcptc-service" "$MODEL" out/service/long.ids --tmp out/service
```

分别启动以下配置，客户端执行完一组后停止服务，再进行下一组。均使用单卡 `--context 16384 --bf16-index --graph --listen 127.0.0.1:8140`，模型与分词器沿用安装说明。跟踪文件须为本次启动新建，不能追加旧日志。

| 额外参数 | 客户端命令 |
|---|---|
| `--slots 4` | `python3 tests/service_http.py "$TOKENIZER" --batch 4`，随后 `python3 benchmarks/service_load.py --repeat 6` |
| `--queue 1 --slots 1` | `python3 tests/service_pressure.py` |
| `--slots 2`，环境变量 `RCPTC_TRACE_SCHEDULER=1`，标准错误写入 `fair.log` | `python3 tests/service_fairness.py "$TOKENIZER" --trace fair.log`，停止后 `python3 benchmarks/service_trace.py fair.log` |
| `--slots 2 --state-dir out/fresh`，空状态目录，同样启用跟踪，标准错误写入 `agent.log` | `python3 tests/service_branch_cancel.py out/service/eight.ids agent.log` |

每个推测深度单独启动 `rcptc-service --model "$MODEL" --bf16-index --mtp N` 并从 `out/service/check.txt` 输入。TP1 加 `--graph`，TP2 设置两张可用卡、去掉图并加 `--tp 2`。校验方法见[逐请求计数器与任务检查](../../direct_parallel.py)。[历史性能](../20261224-direct-parallel/README.md)和本次服务记录按各自运行条件使用。
