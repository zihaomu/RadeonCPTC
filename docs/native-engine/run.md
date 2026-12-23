# 运行独立 Qwen4 原型

[八阶段进度](README.md) · [实测与限制](../../benchmarks/results/20261223-native-engine/README.md) · [集成版服务](../runtime.md)

这条路径直接构建仓库内的 C++ 与 HIP 代码，使用 ROCm PyTorch 执行张量运算和 Python 调度。它提供文本 CLI、C++ token ID 命令行和本机实验 HTTP 接口。生产接口仍使用集成版。权重配方和快照格式均处于实验期。

## 环境

已测 Radeon AI PRO R9700 32 GiB，gfx1201，ROCm 10.1 镜像，PyTorch 2.14.0+rocm10.1.0。本轮镜像内的 Python 为 3.13。准备 CMake、Ninja、支持 C++17 的编译器、HIP、ROCm PyTorch、tokenizers 和 safetensors。在项目根目录运行以下命令。用本机路径设置 MODEL 和 TOKENIZER，选择 Qwen4-35B-A3B 的 CPTC4 Down / MAD Gate-Up 实验文件和配套 tokenizer.json。[权重说明](../../benchmarks/results/20261222-full/README.md)列出转换来源。

```bash
export MODEL=/models/qwen4-35b-a3b-cptc4-down.rad
export TOKENIZER=/models/Qwen4-35B-A3B/tokenizer.json
export PYTHONPATH="$PWD/python"
export RCPTC_HIP_LIB="$PWD/out/native/librcptc_hip.so"
cmake -S . -B out/native -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DRCPTC_HIP=ON -DBUILD_TESTING=ON \
  -DCMAKE_HIP_COMPILER=/opt/rocm/llvm/bin/clang++ \
  -DCMAKE_HIP_COMPILER_ROCM_ROOT=/opt/rocm
cmake --build out/native --parallel 8
ctest --test-dir out/native --output-on-failure
python3 tests/native_gpu.py
python3 tests/native_state.py
python3 benchmarks/native_schedule.py "$MODEL" "$TOKENIZER"
python3 -m rcptc_native "$MODEL" "$TOKENIZER" "Write a Python addition function." --max-new 32
```

限定一张空闲卡执行 TP1，或在两张可用的 gfx1201 上加 `--tp 2`。两卡分片覆盖路由专家，其他算子和会话状态仍由第一张卡持有。默认 TP1、i4r、贪心、不开推测。可选 `--kv bf16` 仅改变 KV，不会把量化模型变成 BF16 权重。词表 ID、上下文、设备和权重编码须与当前 Qwen4 实现匹配。宿主机仍需容纳 PLE 表的文件映射、文件缓存和迁移缓冲。

## 重启与分支

以下命令会重复执行完整 128K Prefill。选用可信的私有本地 NVMe 目录，保留同一组实验文件。不上传含有提示词、历史 ID 或张量的快照。旧的内容对象不会自动清理。

```bash
SESSION=$(mktemp -d)
for action in base save resume; do
  python3 benchmarks/native_session.py "$action" "$MODEL" "$TOKENIZER" "$SESSION"
done
python3 benchmarks/native_tiers.py "$MODEL" "$TOKENIZER" "$SESSION"
for ref in 0 1 2; do
  python3 benchmarks/native_agents.py "$MODEL" "$TOKENIZER" "$SESSION" --reference "$ref"
done
python3 benchmarks/native_agents.py "$MODEL" "$TOKENIZER" "$SESSION"
for action in prepare resume; do
  python3 benchmarks/native_lifecycle.py "$action" "$MODEL" "$TOKENIZER" "$SESSION"
done
```

保存点在发布第一枚 token 之后。恢复时只消费一次待处理 token。分支演示从同一份已执行的提示状态创建可追加输入的游标，原会话保留自己的已发布输出。实现、审查、测试三个分支分别生成最多 8 枚 token。脚本检查与独立运行的一致性、回滚、取消和旧代次拒绝。

用第二个目录做更长的代码续写，并比较完整载入与按需读取。为核对独立 Prefill，建议整组命令使用 `--uniform`，固定 QSA 同分块和 MoE 同分专家的顺序。快照记录计算路径，保存与读取须使用同一选项。去掉整组的 `--uniform` 可检查早期的默认路径。三级池的配额只限制保留的会话张量。活跃工作区、传输缓冲、模型和文件系统缓存单独计费。

```bash
CODE=$(mktemp -d)
python3 benchmarks/native_session.py base "$MODEL" "$TOKENIZER" "$CODE" --task code --limit 32 --uniform --capture
python3 benchmarks/native_session.py resume "$MODEL" "$TOKENIZER" "$CODE" --task code --limit 32 --uniform
python3 benchmarks/native_commit.py "$MODEL" "$TOKENIZER" "$CODE" --uniform
python3 benchmarks/native_paging.py "$MODEL" "$TOKENIZER" "$CODE" --pool-mib 8 --limit 2 --uniform
python3 benchmarks/native_tp.py "$MODEL" "$TOKENIZER"
python3 benchmarks/native_session.py base "$MODEL" "$TOKENIZER" "$(mktemp -d)" --tp 2 --task code --limit 32 --uniform
```

要在同一份 CODE 快照上比较提前 1、2、3 层的候选组和按需读盘，参阅[提前预测 KV 索引](kv-lookahead.md)。

使用 `base --capture` 时，进程在第一个输出点保存副本，随后原进程继续执行，下一进程直接对照这条连续轨迹。去掉 `--capture` 并单独运行 `save` 会多做一次独立 Prefill，同时检验重复执行的稳定性。两种实验的失败原因不同。需要定位重复 Prefill 的差异时，对两个使用相同模型、分词器、提示和分块的保存目录运行以下命令。它只核对清单中记录的对象 ID。每页的实际内容在恢复时校验。

```bash
python3 benchmarks/native_diff.py "$CODE" "$OTHER_CODE"
python3 benchmarks/native_repeat.py "$MODEL" "$TOKENIZER" "$CODE/trace.json" --uniform
```

## 从调度器暂停和恢复

```python
import os
import tempfile
from tokenizers import Tokenizer
from rcptc_native.model import Qwen4
from rcptc_native.scheduler import Scheduler
from rcptc_native.snapshot import Store, identity

model_path, tok_path = os.environ["MODEL"], os.environ["TOKENIZER"]
model = Qwen4(model_path)
scheduler = Scheduler(model, rows=2048, chunk=512, queue=1)
store = Store(tempfile.mkdtemp(), identity(model_path, tok_path))
prompt = Tokenizer.from_file(tok_path).encode(
    "<|im_start|>user\nCount to ten.<|im_end|>\n<|im_start|>assistant\n",
    add_special_tokens=False).ids
ref = scheduler.submit("owner", prompt, limit=16)
while True:
    scheduler.tick()
    ids, stop, reused = scheduler.drain(ref)
    if ids or stop:
        break
if not stop:
    handle = store.save(scheduler.pause(ref))
    frame = store.restore(handle, "owner")
    ref = scheduler.resume("owner", frame, additional=15)
    while not stop:
        scheduler.tick()
        more, stop, _ = scheduler.drain(ref)
        ids.extend(more)
print(ids)
```

调度器按访问域复用有完整状态的前缀。输出队列须在暂停前读空。调用方负责隔离不同用户、维护权重身份、限制活跃请求及保存快照 ID。已暂停的状态可交给 `Tiers.park`，通过 `take` 恢复，或用 `checkpoint` 保存同一访问域的整组句柄。分组恢复时可用 `Store.restore_group` 指定分支名。当前快照仅支持主干贪心状态。

## 可选的量化和草稿实验

```bash
python3 benchmarks/native_kv.py "$MODEL" "$TOKENIZER"
python3 benchmarks/native_alignment.py "$MODEL" "$TOKENIZER"
python3 benchmarks/native_mtp.py "$MODEL" "$TOKENIZER" --uniform --calibration "$SESSION/short.json"
for depth in 0 1 3; do
  python3 -m rcptc_native "$MODEL" "$TOKENIZER" "Write a Python addition function." \
    --max-new 12 --uniform --mtp "$depth"
done
python3 -m rcptc_native "$MODEL" "$TOKENIZER" "Write a Python addition function." \
  --max-new 12 --calibration "$SESSION/short.json"
```

固定深度和校准模式使用 TP1、i4r、短行统一计算路径。校准按已提交 token 的实际耗时拟合，比较 3 个提示和 1 个留出提示。切换决策受剩余输出、可用验证行数和显存约束。校准文件限定模型、分词器、数学路径和长度上限。不能据此启用长窗推测。输出中的 rounds 记录每轮深度、草稿数、接受数和耗时。禁用这些选项即可回到默认贪心路径。

`--profiles` 另接受本地可信的 JSON 数组。每项使用 [Profile](../../python/rcptc_native/policy.py) 的字段。weights 为权重文件 SHA-256，kv 为 i4r 或 bf16，tp 和 max_context 限定适用范围，fixed_bytes 按卡给出含权重、工作区、递归状态等的保守固定预算，seconds_per_token 为实测成本，quality_passed 必须经过单独验收。超过预算或缺少合格配方时拒绝准入。当前只为同一权重选择 KV，不在已有会话中切换权重。仓库没有预置已获生产许可的配方。

## 新阶段的独立引擎实验

[任务进度](progress.md) · [各项测量和限制](../../benchmarks/results/20261223-native-progress/README.md)

沿用本页环境和模型变量。C++ 执行器另需 C++20 和采用新 C++ ABI 的 ROCm PyTorch。以下构建复用上面的 HIP 配置。构建时通过 Python 定位 LibTorch。独立命令行直接加载 RAD，执行 TP1 的 40 层主干、分块 Prefill、贪心 Decode 和 EOS 停止。运行时不启动 Python，仍需可加载的 ROCm、LibTorch 和主机端 BLAS 动态库。Python 文本入口使用同一个生成函数，分词和权重准备在 Python 中完成。

```bash
cmake -S . -B out/native -DRCPTC_NATIVE_ATEN=ON
cmake --build out/native --parallel 6
ctest --test-dir out/native --output-on-failure
printf '%s\n' '248045 846 198 3710 369 279 6511 314 9338 30 21134 440 799 3299 13 248046 198 248045 74455 198 248068 271 248069 271' | out/native/rcptc-qwen4 "$MODEL" 8 2048
python3 benchmarks/native_cli.py out/native/rcptc-qwen4 "$MODEL" "$TOKENIZER"
python3 -m rcptc_native "$MODEL" "$TOKENIZER" "Write a Python addition function." --cpp --max-new 8
python3 benchmarks/native_cpp.py "$MODEL" "$TOKENIZER" --sizes 128 2112
python3 tests/native_batch_gpu.py
python3 benchmarks/native_http.py "$MODEL" "$TOKENIZER"
python3 benchmarks/native_schedule.py "$MODEL" "$TOKENIZER" --cpp --profile
```

独立程序的两个可选整数依次为最多新生成的 token 数和 Prefill 块大小。每行输入一组已套用模板的十进制 ID，空格分隔，每行返回一份 JSON。每次请求从空状态开始。仅加载可信的实验权重，范围限于当前 Qwen4-35B-A3B 的 MAD Gate/Up、CPTC4 Down、i4r 配置。程序不提供分词或文本转码。安装到另一目录后，需将 ROCm PyTorch 的 torch/lib 以及对应的 host-math/lib 加入动态库搜索路径。

下面的服务仅供可信本机单用户测试，监听 127.0.0.1。请求共享同一前缀缓存，没有身份认证。只接受 token ID，按 NDJSON 返回增量 ID、停止原因和复用长度。示例输入是原始 token ID。客户端需要自行应用 Qwen4 模板、分词和解码。生产环境的 OpenAI 兼容接口仍由集成服务提供。

```bash
python3 -m rcptc_native.serve "$MODEL" --port 8081 --capacity 4 --prefixes 2
```

在另一个终端请求本机服务。

```bash
curl --no-buffer http://127.0.0.1:8081/generate \
  -H 'Content-Type: application/json' \
  -d '{"input_ids":[248045,846,198,3710,369,279,6511,314,9338,30,21134,440,799,3299,13,248046,198,248045,74455,198,248068,271,248069,271],"max_new_tokens":8}'
```

### 单卡对照与 128K 恢复

在独立的普通执行路径上，`--moe-graphs` 和 `--fused` 分别开启单行 MoE 子图和 HIP 融合。两者都与 `--cpp` 分开测。CODE 指向本页前面创建的 `--uniform --capture` 目录。异步存储实验在相邻的临时目录写入一份副本。

```bash
RUN=$(mktemp -d)
python3 benchmarks/native_accel.py "$MODEL" "$TOKENIZER" --size 128 --limit 8
python3 benchmarks/native_resume.py "$MODEL" "$TOKENIZER" "$CODE" --steps 8
python3 benchmarks/native_storage.py "$CODE"
python3 benchmarks/native_admit.py "$MODEL" "$TOKENIZER" "$CODE"
python3 tests/native_storage.py
python3 tests/native_verify.py
python3 benchmarks/native_profile.py "$MODEL" "$TOKENIZER" "$RUN/tp1" --steps 3
python3 benchmarks/native_parity.py "$MODEL" "$TOKENIZER" "$RUN/single" --repeat 2
```

### 双卡分片与通信

在两张空闲的 R9700 上运行。默认保留输入通道分片。`--tp 2 --tp-layout output` 选择保留完整 K 的输出分片。可再加 `--tp-overlap` 改变提交顺序。两种布局的快照身份独立。配置项只改变路由专家，注意力和状态仍由第一张卡持有。性能记录采用重复的无跟踪对照，分开报告有跟踪的耗时。

```bash
python3 benchmarks/native_shards.py "$MODEL" "$TOKENIZER"
python3 benchmarks/native_tp.py "$MODEL" "$TOKENIZER" --uniform --layout output --overlap
python3 benchmarks/native_parity.py "$MODEL" "$TOKENIZER" "$RUN/peer" --tp 2 --layout output --transport peer
python3 benchmarks/native_profile.py "$MODEL" "$TOKENIZER" "$RUN/tp2" --steps 3 --tp 2 --layout output
python3 benchmarks/native_overlap.py "$MODEL" "$TOKENIZER" --sizes 512 2048
```

复查 PyTorch 确定性选项时，先单卡、再双卡运行以下两条。首轮仅执行同一份 128K 代码输入的前 8K，之后从空状态执行全部 128K。两次测试分别保存输入摘要、逐层统计摘要、完整 logits 摘要、ID 和停止原因。该选项仅约束 PyTorch 支持的算子，不能保证所有 HIP 内核或两条分片路径等价。

```bash
python3 benchmarks/native_parity.py "$MODEL" "$TOKENIZER" "$RUN/det1" --deterministic --warm-prefix 8192
python3 benchmarks/native_parity.py "$MODEL" "$TOKENIZER" "$RUN/det2" --deterministic --warm-prefix 8192 --tp 2 --layout output --transport peer --overlap
```

### 推测验证

另备 [RadixArk BF16 草稿权重](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2)，用 DRAFT 指向含 config.json 和 model.safetensors 的目录。保持原有主干不变。实验调用主干全词表投影，比较关闭推测、最多七草稿的直链、首个位置分叉的双路径和 MTP3。仅支持单卡贪心，不写入会话快照。

```bash
python3 benchmarks/native_dflash.py "$MODEL" "$TOKENIZER" "$DRAFT" --size 128 --limit 16
python3 benchmarks/native_dflash.py "$MODEL" "$TOKENIZER" "$DRAFT" --size 2112 --limit 16
```
