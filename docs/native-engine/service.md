# RadeonCPTC Direct 服务

[架构与里程碑](rust-control-plane.md) · [原生 CLI](direct.md) · [测试报告](../../benchmarks/results/20261224-service/README.md) · [双卡 MTP3 流式实测](../../benchmarks/results/20261224-decode/README.md) · [进度](progress.md)

这是 Rust + Tokio、C++ Direct 和 HIP 的独立开发版。先在一张空闲 R9700 上跑通，再测双卡。使用隔离的本地端口。服务没有内置鉴权，状态目录包含可恢复的会话内容。仅向同一访问域的可信客户端开放。

## 构建

Linux x86-64、gfx1201、支持 gfx1201 的 ROCm 与 rocBLAS、CMake 3.22+、Ninja、C/C++17、Rust 1.90 与 Cargo。验证环境使用 ROCm 10.1。准备 Qwen4-35B-A3B 的实验 RAD 文件（CPTC4 Down、MAD Gate/Up）和匹配的 tokenizer.json。示例中的模型路径需要按部署环境设置。模型与分词器独立提供。

```bash
export ROCM_PATH=/opt/rocm
export MODEL=/models/qwen4-35b-a3b-cptc4-down.rad
export TOKENIZER=/models/qwen4/tokenizer.json
export PREFIX="$PWD/out/direct-01"
bash runtime/build-direct.sh "$PWD/out/direct-build" "$PREFIX"
export PATH="$PREFIX/bin:$PATH"
```

构建脚本在新前缀内安装 `rcptc-service`、`rcptc-direct`、动态库、头文件和许可证记录。首次使用 Cargo 需要下载锁定依赖，已有完整缓存时可设置 `CARGO_NET_OFFLINE=true`。安装后仅需 ROCm 系统库、模型及相应分词器。保留整个目录的相对结构。只需 C++ 的调用方可以继续使用[原生构建步骤](direct.md#构建与启动)，无需 Cargo。

## 启动与请求

[最新原生实验及开关](direct-optimization.md)包含分头 TP2、图内复制与 DFlash2 的启动示例。DFlash2 使用本地 BF16 草稿包和 7 个候选，只支持单槽。它与 MTP 和持久化会话互斥。W8A8 实验也不支持快照。

选择可用的逻辑 GPU。打开 `--graph` 后，TP1 使用逐槽单步图，TP2 使用实验性[分段图](direct.md#原生-prefilltp2-和-mtp-的执行细节)。合批 Decode 走显式流。多槽示例预留 16K **共享**上下文容量。Web 服务与命令行 ID 模式均使用贪心采样。

```bash
HIP_VISIBLE_DEVICES=0 rcptc-service --model "$MODEL" --tokenizer "$TOKENIZER" \
  --listen 127.0.0.1:8140 --context 16384 --slots 4 --chunk 512 --graph --bf16-index
```

在另一个终端执行。去掉 `"stream":true,` 可获得完整 JSON 响应和用量。

```bash
curl -fsS http://127.0.0.1:8140/v1/models
curl -N -H 'Content-Type: application/json' http://127.0.0.1:8140/v1/chat/completions \
  -d '{"model":"Qwen4-35B-A3B","stream":true,"temperature":0,"max_tokens":64,"messages":[{"role":"user","content":"写一个加法函数。"}]}'
```

双卡需要双向 HIP P2P。第一个命令面向多会话，第二个命令面向单槽推测。每次仅启动一个实例。128K 输入配 192 个输出时，单槽使用 133120 个位置的预算。

```bash
HIP_VISIBLE_DEVICES=0,1 rcptc-service --model "$MODEL" --tokenizer "$TOKENIZER" \
  --listen 127.0.0.1:8140 --context 16384 --slots 2 --tp 2 --bf16-index
HIP_VISIBLE_DEVICES=0,1 rcptc-service --model "$MODEL" --tokenizer "$TOKENIZER" \
  --listen 127.0.0.1:8140 --context 133120 --slots 1 --tp 2 --mtp 3 --bf16-index --chunk 512 --max-new 192
```

### 能力边界

| 入口或参数 | 行为 |
|---|---|
| HTTP | `GET /v1/models` 与 `POST /v1/chat/completions` 文本子集。可选首条 system，之后 user、assistant 交替并以 user 结束。支持 `max_tokens`、`temperature=0`、`stream`。未知字段、工具、多模态和随机采样会被拒绝 |
| 输出 | SSE 仅发送已验证文本，结尾为停止原因和 `[DONE]`。普通 JSON 计入实际采样的 EOS。HTTP 断开触发取消，已经发往设备的一轮会先排空 |
| `--queue`、`--slots` | 命令通道默认 32，槽位 1–16。每请求预留输入长度加最大输出减一，向上取整至 256 token 一页。慢读者有独立的 16 条输出缓冲，满 30 秒后释放设备槽。并发数、槽位数与真实 batch 分开计量 |
| 前向 | Prefill 逐请求分块，最多 4 条就绪 Decode 在一次前向中计算。稠密投影和专家执行合批，QSA、GDN 和 PLE 保持独立状态。最大合批数同时受槽位和 chunk 限制 |
| TP2 | 两卡分片路由专家和词表，首卡持有注意力和递归状态。默认关闭图，允许 `--graph` 试验，不能搭配 `--packed-prefill`。设备错误隔离整个执行器，进程重启后重新加载 |
| 推测 | `--mtp 0` 为默认值。深度 1–3 限单槽，chunk 需大于深度。MTP 不支持持久化。Direct 尚未接入 DFlash2、多槽 MTP 或运行中自动换量化 |
| 上下文 | Direct 上下文参数上限 1M。[长输入验证](verification-horizon.md)使用原生 CLI。HTTP 请求体大小、可用显存和会话数单独约束服务。会话快照增加可恢复总量，不扩大单次前向支持的窗口 |

### ID 驱动

省略 `--listen` 和 `--state-dir` 时按行接收已套模板的十进制 ID，输出一行 JSON。与 [Direct CLI](direct.md) 使用相同的输入约定。Rust 的 ID 模式逐行等待上一个请求完成，并发压测使用 HTTP。未安装到标准相对位置时，使用 `--library` 指定本机构建的可信动态库。

```bash
HIP_VISIBLE_DEVICES=0 rcptc-service --model "$MODEL" --graph --bf16-index \
  --context 133120 --max-new 192 < prompts.ids
```

## 三级存储和 Agent 分支

启动时加 `--state-dir` 开启本地状态接口。未指定 `--listen` 时每行输入改为一条 JSON 命令。HTTP 实例通过 `POST /rcptc/session` 接收同样的 JSON。普通聊天请求不会自动持久化。会话接口直接接收 token ID，调用方负责提供正确的模板。

```bash
export STATE="$PWD/out/local-sessions"
umask 077
HIP_VISIBLE_DEVICES=0 rcptc-service --model "$MODEL" --context 133120 \
  --slots 4 --bf16-index --graph --state-dir "$STATE" --domain project \
  --ram-mib 1024 --disk-mib 4096 < commands.jsonl
```

| 命令 | 语义 |
|---|---|
| `{"ids":[1,2,3],"max_new":1,"save":"base"}` | 保存完整游标。示例 ID 只展示协议。复现实验请用真实提示 ID。输入完成后首个预测仍为待消费 token |
| `{"from":"base","max_new":8}` | 继续生成，消费待处理 ID 一次。若 base 已遇 EOS，拒绝续写 |
| `{"from":"base","branches":[[100],[200],[300]],"max_new":8}` | 从已消费前缀追加三个不同后缀。放弃父会话尚未消费的预测。完整 KV 页只读共享，尾页、递归状态、游标独立。按输入顺序返回各分支 |
| `{"from":"base","fork":[100],"save":"child","max_new":8}` | 将一个分支保存为新提交点。回滚时重新选择 base。磁盘名称不可覆盖，不会撤销外部工具或客户端已收到的内容 |
| `{"ids":[1,2,3,4],"reuse":true,"max_new":8}` | 在本访问域查找能复用的最长完整检查点。保留至少一个输入用于生成，未命中时正常预填充 |

**原会话续写与追加新输入。** 原会话按已保存的游标续写，允许部分页。对 `fork`、`branches` 和 `reuse`，只复用恰好落在完整 Prefill 分块末尾的提示检查点。未对齐的最后一块与后缀一起计算时可能产生不同的首个预测。通过 `from` 追加新后缀时，若父快照不能直接共享，回退到更早的兼容检查点或从头计算。`replayed_prefix_tokens` 表示这种显式分支每条需重算的父历史长度。`reuse` 直接查找兼容前缀，未命中时 `restored_tokens` 为零。生成多枚 token 后保存的状态可以续写，但不能直接作为新提示的共享检查点。

`restored_tokens` 只统计实际载入的历史。状态含 i4r KV、QSA 索引与尾部、GDN、卷积、PLE 和 token 历史。快照按模型文件内容、分词器、执行配置、布局版本和访问域区分。禁用 MTP。保持建档时的分词器参数及所有执行设置一致，RAM 和磁盘预算可改变。首次打开状态目录要读取模型文件计算身份，启动耗时单列。

**容量管理。** 活跃状态驻留显存，显式保存时先导出到主机，再同步数据文件并原子发布不可变快照。文件写满会拒绝发布。热快照按最近访问顺序保留在 RAM，预算不足时淘汰。恢复自动选择 RAM 或文件，`--ram-mib 0` 禁用热缓存。主机缓存预算不包含模型映射和临时传输，另有两个并发状态命令的上限。磁盘预算按访问域与兼容配置对应的目录计算。服务不自动删除持久化的用户快照。活跃请求逐层按需读取 NVMe 和提前预测索引仍未启用。

## 观测调度行为

诊断时在启动命令前设置 `RCPTC_TRACE_SCHEDULER=1`，将标准错误重定向到新文件。记录包括每次准入的等待时长、句柄、共享页、每轮参与请求、行数、同步调用耗时、游标和退役。日志不含提示文本和 token ID，仍需保护请求长度等元数据。服务退出后执行 `python3 benchmarks/service_trace.py scheduler.log` 检查代次和资源回收。性能对比请关闭跟踪。队列等待按进入调度器到发起准入计时，含设备忙时等待。调用间隔包含空闲、日志和请求处理，不能直接当作 GPU 空转时间。

## 验收和回退

```bash
cargo test --locked --manifest-path rust/Cargo.toml
# HTTP 测试需要已启动的四槽服务，以及 Python tokenizers 测试依赖。
python3 tests/service_http.py "$TOKENIZER" --batch 4
python3 benchmarks/service_load.py --repeat 6
# 停止服务并释放设备后，准备单行 ID 文件，首个预测需为非 EOS。
HIP_VISIBLE_DEVICES=0 python3 tests/service_state.py "$PREFIX/bin/rcptc-service" \
  "$MODEL" prompt.ids --tmp "$PWD/out"
```

完整的本地测试步骤见[服务验收记录](../../benchmarks/results/20261224-service/README.md#复测)。HTTP 服务使用 SIGINT 或 SIGTERM 停止准入并等待请求排空。更新时安装到新前缀，先用同样的固定输入测试，再切换服务命令。回退时停止新进程，重新使用旧前缀启动。保留原状态目录，无法载入时用原版本恢复或根据原始输入显式重算。现有 [集成版入口](../runtime.md) 仍可单独运行，未实现跨引擎导入快照。
