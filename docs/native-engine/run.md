# 运行独立 Qwen4 原型

[八阶段进度](README.md) · [实测与限制](../../benchmarks/results/20261223-native-engine/README.md) · [集成版服务](../runtime.md)

这条路径直接构建仓库内的 C++ 与 HIP 代码，使用 ROCm PyTorch 执行张量运算和 Python 调度。它提供文本 CLI 和可调用的会话接口。现有 HTTP 服务仍使用集成版。权重配方和快照格式均处于实验期。

## 环境

已测 Radeon AI PRO R9700 32 GiB，gfx1201，ROCm 10.1 镜像，PyTorch 2.14.0+rocm10.1.0，Python 3.12。准备 CMake、Ninja、支持 C++17 的编译器、HIP、ROCm PyTorch、tokenizers 和 safetensors。在项目根目录运行以下命令。用本机路径设置 MODEL 和 TOKENIZER，选择 Qwen4-35B-A3B 的 CPTC4 Down / MAD Gate-Up 实验文件和配套 tokenizer.json。[权重说明](../../benchmarks/results/20261222-full/README.md)列出转换来源。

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
