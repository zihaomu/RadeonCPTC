# RadeonCPTC 1.0 开发版使用指南

适用范围是 Linux x86-64、AMD Radeon AI PRO R9700（gfx1201）、Qwen4-35B-A3B 文本推理。实测使用同一台服务器上的 32 GiB 卡和 503 GiB 主机内存。模型约 39.19 GiB，单卡会使用主机内存卸载专家和 n-gram 表。多卡先检查双向 P2P。其他型号、跨主机、多模态和训练尚未验证。

## 从源码安装

需要 Git、GNU tar、binutils、GCC/G++ 14、CMake、Ninja、支持 gfx1201 的 ROCm、FFmpeg 开发库、Python 3.11 以上和 PyYAML。测试环境为 ROCm 10.1 和 Python 3.13。离线环境可提前准备包含固定提交的上游 Git 仓库。选择新的构建目录和专用安装前缀。编译包含多个大型 HIP 文件，耗时较长。

```bash
set -eu
git clone https://github.com/zihaomu/RadeonCPTC.git
cd RadeonCPTC
git clone --no-checkout --filter=blob:none https://github.com/zihaomu/radiance.git out/upstream
git -C out/upstream fetch origin 5a82446fe12c2f2e0b0cd4c9d87d6bc9dbd713c9
export PREFIX="$PWD/out/radeoncptc"
JOBS=12 bash runtime/build.sh out/upstream out/build "$PREFIX"
export PATH="$PREFIX/bin:$PATH"
radeoncptc --version
radeoncptc doctor --cpu
```

构建从固定提交导出干净源码，不读取上游工作树修改。构建时复用 Apache-2.0 Radiance 的模型加载器、Qwen4 计算图、内存管理、通信、MTP、调度和 HTTP 服务，以及离线 GPTQ 和校准实现。新增的静态注册表把设备内核、架构和量化逻辑链接进 `rc-engine` 和 `rc-convert`。运行时无需上游程序、源码或插件目录。系统动态库和 ROCm 仍须匹配。API 返回的上游引擎指纹保留，产品版本和二进制摘要通过 `doctor` 查看。

## 已有整模

以下用法中的设备编号是进程可见的 HIP 序号。请按当前设备映射选择可用卡。示例使用自己的 CPTC Down 模型。正式 IQR-V4 也可以直接读取。启动日志会打印 CPTC Down 数量、文件大小、KV、TP、MTP 和上下文。完整占用和内存放置以加载日志为准。

```bash
unset FREETOKEN_IQR_CPU_PANEL
export MODEL=/models/qwen4-35b-a3b-cptc4-down.rad
export HIP_VISIBLE_DEVICES=0
radeoncptc doctor --model "$MODEL"
radeoncptc inspect "$MODEL" --deep --sha256
radeoncptc generate "$MODEL" '请只回答中国首都的名字。' --tokens 128
```

单卡默认为 8K、i4r、MTP0、并发 1。对话模式输出最终答复。输出预算不足时可能只生成推理 token，此时增大预算。原始文本补全加 `--raw`。以下为双卡用法。MTP3 是实验设置，固定深度下复测和不同深度之间的输出一致性是两项不同检查。

```bash
export HIP_VISIBLE_DEVICES=0,1
radeoncptc doctor
radeoncptc bench "$MODEL" 'The capital of France is' --raw --tokens 64 --repeat 3 \
  --tp 2 --mtp 3 --context 131072
radeoncptc serve "$MODEL" --tp 2 --context 131072 --batch 1 --check
radeoncptc serve "$MODEL" --tp 2 --context 131072 --batch 1 --port 8000
```

`--context` 设置可容纳的最大序列长度，实际输入与输出共享窗口。`bench` 使用给定提示，报告启动时间、每次请求的实际 token 数、服务端 Prefill 和 Decode 计时、客户端耗时。完整对照使用 [配对脚本](../benchmarks/serve.py)。测试近 1M 的配置如下。

```bash
radeoncptc serve "$MODEL" --tp 2 --wire wht6 --kv i4r --mtp 3 \
  --context 1048576 --chunk 2048 --batch 1 --port 8000
```

`--wire exact` 可关闭有损 WHT6 传输。i4r 为默认 KV，另有 bf16 和 i8。实验选项 seal-a、seal-b、seal-d 限 TP2、单请求、分块不超过 2048、MTP0 或 3，采用旋转标量量化。它们不使用权重的 16 位 CPTC 状态机。所有配置都关闭前缀复用和 KV 流式卸载。请勿将近 1M 的单请求测试外推到四路并发。

## HTTP 与并发

服务默认只监听本机，不附带鉴权。并发测试可使用 `--context 8192 --batch 4`。请求用 `model=qwen4`，聊天传 `messages`，补全传 `prompt`，贪心使用 `temperature=0`。支持 `stream=true`、SSE 结束标志、`stream_options.include_usage` 和连接断开回收。输出上限接受正 int32，兼容 `-1` 表示按上下文剩余空间限制。生产调用建议明确指定正数。

```bash
curl -fsS http://127.0.0.1:8000/v1/models
curl -fsS http://127.0.0.1:8000/v1/completions -H 'Content-Type: application/json' \
  -d '{"model":"qwen4","prompt":"The capital of France is","temperature":0,"max_tokens":32}'
curl -N http://127.0.0.1:8000/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"model":"qwen4","messages":[{"role":"user","content":"介绍 RDNA4"}],"max_tokens":256,"stream":true,"stream_options":{"include_usage":true}}'
```

## 从 BF16 转换

需提供本地 BF16 权重、`tokenizer-compat` 和独立的校准语料。校准依赖 ROCm PyTorch、Transformers 的 Qwen4Moe 支持、PyArrow 和 Safetensors。验证环境使用 PyTorch 2.14.0+rocm10.1.0、Transformers 5.26.0、PyArrow 26.0.1、Safetensors 0.8.0。安装包不含权重或语料。

```bash
: "${BF16:?BF16 directory}" "${CORPUS:?chat parquet}" "${OUTPUT:?new output file}"
export HIP_VISIBLE_DEVICES=0
radeoncptc inspect "$BF16"
radeoncptc calibrate "$BF16" "$CORPUS" out/cal --device cuda --threads 16 \
  --seed 3540 --length 256 --sequences 32 --batch-size 2
radeoncptc quantize "$BF16" --grams out/cal/bf16-grams -o "$OUTPUT" --plan-only
# 本轮验证使用五张可见卡。单卡沿用 HIP_VISIBLE_DEVICES=0 和 --gpus 0。
export HIP_VISIBLE_DEVICES=0,1,2,3,4
OMP_NUM_THREADS=12 OPENBLAS_NUM_THREADS=1 radeoncptc quantize "$BF16" \
  --grams out/cal/bf16-grams -o "$OUTPUT" --gpus 0,1,2,3,4
radeoncptc inspect "$OUTPUT" --deep --sha256
HIP_VISIBLE_DEVICES=0 radeoncptc generate "$OUTPUT" "中国的首都是哪里？"
# 双卡使用 1M 窗口。复现实验速度时额外指定 --mtp 3。
HIP_VISIBLE_DEVICES=0,1 radeoncptc serve "$OUTPUT" --tp 2 --context 1048576 --port 8000
```

`--plan-only` 只验证转换计划。[从 BF16 全量转换的实测记录](../benchmarks/results/20261222-full/conversion.md)使用五张 R9700，写入 39.19 GiB 文件耗时 69 分 42 秒。校准、散列和深度核验另计。保留原始输入、输出旁的 `.inputs.json` 和中断日志，使用相同参数加 `--resume` 续转。重新校准可能改变码流。已有投影缓存时也可采用[缓存组装](checkpoint.md)流程。

## 验证、打包与回滚

```bash
ctest --test-dir out/build/library --output-on-failure
python3 tests/moe.py out/build/library
python3 tests/service.py "$PREFIX/bin/radeoncptc" "$MODEL" out/smoke.log --tp 1 --batch 4
bash runtime/package.sh "$PREFIX" out/radeoncptc-linux-gfx1201.tar.gz
(cd out && sha256sum -c radeoncptc-linux-gfx1201.tar.gz.sha256)
```

前三条命令分别需要可见的 gfx1201、ROCm PyTorch、可用权重和新日志路径。GitHub 托管任务验证 CPU、模拟安装包和已发布的配对统计，任务摘要注明未运行的硬件测试。真实权重留在本地。

### 在已分配设备上复测安装包

先核对来源可信的归档摘要，解压到独立空目录，再对实际安装文件执行测试。下面的命令假设可用的 HIP 序号为 0 和 1，使用 8K 上下文。使用新日志目录以保留每次运行的记录。只验证单卡时执行第一条测试即可。

```bash
mkdir out/qualification
HIP_VISIBLE_DEVICES=0 python3 tests/service.py "$PREFIX/bin/radeoncptc" "$MODEL" \
  out/qualification/tp1.log --tp 1 --batch 4 --rounds 32
HIP_VISIBLE_DEVICES=0,1 python3 tests/service.py "$PREFIX/bin/radeoncptc" "$MODEL" \
  out/qualification/tp2.log --tp 2 --mtp 3 --batch 4 --rounds 32
```

测试先检查二进制摘要、设备和双向 P2P，再启动服务。每轮覆盖流式和非流式输出、中文聊天、请求错误、断开连接后的回收及并发响应归属。加上 `--rounds 32` 后，四个客户端还会合计执行 128 个请求，输出上限在 24、32、48、64 之间变化。最终检查同一请求能否重放。标准输出为分阶段的 JSON 记录，服务日志写入指定路径。断言失败或进程异常均返回非零状态。此过程只验证短时行为。

### 构建本地镜像

容器构建以安装前缀为上下文，使用已有的 ROCm 运行环境镜像作为基础。基础镜像需与构建环境 ABI 匹配，并提供 PyYAML、Python 及系统依赖。以下例子不会推送镜像。

```bash
: "${BASE:?local ROCm base image}"
docker build -f runtime/Dockerfile --build-arg BASE="$BASE" -t radeoncptc:1.0-dev "$PREFIX"
docker run --rm radeoncptc:1.0-dev doctor --cpu
docker run --rm --device=/dev/kfd --device=/dev/dri --group-add video --group-add render \
  -e HIP_VISIBLE_DEVICES=0 -v "$MODEL:/model.rad:ro" radeoncptc:1.0-dev \
  generate /model.rad '请只回答中国首都的名字。'
```

升级时安装到新前缀，保留上一套程序和模型。先运行 `doctor`、模型摘要检查及本机请求测试，再切换服务入口。回滚时停止新进程，恢复旧前缀和相应的模型路径。原版未适配的上游程序只能用其支持的原始文件。卸载只需移除专用安装目录，校准数据、日志和权重由用户另行管理。

### 验证排队和断开恢复

短时压测使用固定的到达顺序、8K 窗口和四个服务槽位。测试客户端与服务在同机运行。准备一个新日志目录后，在仓库根目录执行以下命令。

```bash
mkdir out/traffic
HIP_VISIBLE_DEVICES=0,1 python3 tests/service.py "$PREFIX/bin/radeoncptc" "$MODEL" \
  out/traffic/server.log --tp 2 --mtp 3 --batch 4 \
  --traffic-log out/traffic/requests.json --bursts 8
```

每两秒安排一组 8 个请求，组内相隔 10 毫秒，分别使用 256、2K、6K 输入。每组一个客户端收到首个 token 后断开，一个客户端每读一条数据暂停 25 毫秒。完整请求最多生成 32 个 token。测试检查每个完整响应的 token 数、SSE 结束和终止原因，结束时核对运行及等待请求数、占用的 KV token 和字节数。随后重放固定短请求，核对 token ID。

日志以同一单调时钟记录计划和实际发送时间、每次收到输出的时间和累计 token 数，以及完成或失败时间。约每 50 毫秒读取一次服务队列和 KV 占用。等待数为采样值，单请求在服务端排队的精确时长仍需引擎追踪。统计窗口从首个请求发出到最后一个请求结束，包含计划空闲时间。吞吐分子只计完整响应。该用例用于检查回收行为，不能据此估算饱和吞吐。
