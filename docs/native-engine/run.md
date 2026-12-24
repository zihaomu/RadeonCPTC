# 运行独立 Qwen4 原型

[八阶段进度](README.md) · [实测与限制](../../benchmarks/results/20261223-native-engine/README.md) · [集成版服务](../runtime.md)

要使用脱离 PyTorch 和 ATen 的单卡或双卡版本，请从 [Direct 构建与运行](direct.md) 开始。以下命令保留给旧执行器对照和仍依赖旧路径的功能。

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

限定一张空闲卡执行 TP1，或在两张可用的 gfx1201 上加 `--tp 2`。默认 Python 双卡路径只拆分路由专家。下文的 C++ TP2 同时拆分 QSA 和 GDN。默认 TP1、i4r、贪心、不开推测。可选 `--kv bf16` 仅改变 KV，不会把量化模型变成 BF16 权重。词表 ID、上下文、设备和权重编码须与当前 Qwen4 实现匹配。宿主机仍需容纳 PLE 表的文件映射、文件缓存和迁移缓冲。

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

沿用本页环境和模型变量。C++ 执行器另需 C++20 和采用新 C++ ABI 的 ROCm PyTorch。以下构建复用上面的 HIP 配置。构建时通过 Python 定位 LibTorch。独立命令行直接加载 RAD，执行 TP1 或 TP2 的 40 层主干、分块 Prefill、贪心 Decode 和 EOS 停止。运行时不启动 Python，仍需可加载的 ROCm、LibTorch 和主机端 BLAS 动态库。Python 文本入口使用同一个生成函数，分词和权重准备在 Python 中完成。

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

在独立的普通执行路径上，`--moe-graphs` 和 `--fused` 分别开启单行 MoE 子图和 HIP 融合。下列旧基线分别测量，组合实验见下文。CODE 指向本页前面创建的 `--uniform --capture` 目录。异步存储实验在相邻的临时目录写入一份副本。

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

### 确定性 QSA、C++ 融合和原生 TP2

**实验限制**　原有固定顺序 QSA 在 128K 旧模板代码样本上逐步一致，但两种卡数都没有给出函数。原生 TP2 强制固定归约。`--bf16-index` 独立控制索引舍入。详见[长输入对照](../../benchmarks/results/20261223-native-focus/README.md)与[原失败记录](../../benchmarks/results/20261223-native-triad/README.md)

以下命令使用上面编译的独立程序和库。使用同一份权重和分词器，两种模式都固定 i4r、2K 分块、贪心和 32 枚输出上限。TP1 需要一张空闲的 gfx1201，TP2 需要两张双向 peer 可达的 gfx1201。先在宿主机确认物理卡与 HIP 可见序号，分别限制进程的可见卡。

```bash
export PYTHONPATH="$PWD/python"
export RCPTC_HIP_LIB="$PWD/out/native/librcptc_hip.so"
python3 -m rcptc_native "$MODEL" "$TOKENIZER" "Write an addition function." \
  --cpp --ordered-qsa --moe-graphs --fused --chunk 2048 --max-new 32
python3 -m rcptc_native "$MODEL" "$TOKENIZER" "Write an addition function." \
  --cpp --tp 2 --fused --chunk 2048 --max-new 32

# 同一个进程中可连续输入多行 ID，模型和图可复用，会话每行重建。
printf '%s\n' '248045 846 198 3710 369 279 6511 314 9338 30 21134 440 799 3299 13 248046 198 248045 74455 198 248068 271 248069 271' | \
  out/native/rcptc-qwen4 "$MODEL" 32 2048 --ordered-qsa --fused --moe-graphs --stats
printf '%s\n' '248045 846 198 3710 369 279 6511 314 9338 30 21134 440 799 3299 13 248046 198 248045 74455 198 248068 271 248069 271' | \
  out/native/rcptc-qwen4 "$MODEL" 32 2048 --tp2 --fused --stats
```

- `--ordered-qsa` 固定四个索引头的 FP32 累加次序，分数相同按组号升序。TP1 默认保留旧路径。C++ TP2 自动开启新路径并使用输出通道分片。Python 参考模型还需启用 `uniform`，命令行会自动处理。快照身份包含数值路径、TP 数和分片布局。直接调用 Python 的 `identity` 时，双卡输出分片要传 `tp=2, tp_layout='output'`。
- `--moe-graphs` 捕获 TP1 的单行路由专家子图。首次运行预热，下次捕获并重放。多行、受保护专家所在层走直接执行。TP2 不支持该参数。融合开关覆盖 GDN 和 PLE 卷积、QSA 的带符号旋转。
- `--stats` 的 `prefill_us` 从收到有效 ID 到第一次取出贪心 ID，`decode_us` 覆盖之后的生成步。其余为实例累计计数，计算单次请求需取差值。`capture_us` 为主机调用图捕获和实例化的累计时间，不含预热。`direct_moe`、`replays` 按层计数。`paired_qsa_tiles` 为参与两两合并的查询块数。
- C++ `generate` 在会话内保留分片缓存。兼容的 `batch` 接口在调用前后拆分和合并状态，适合检查与恢复。当前实验 HTTP 接口仍沿用单卡配置。

### 长输入质量、TP2 传输与图重放

先构建上面的原生 ATen 执行器。以下配置使用固定顺序的 QSA、2K 分块、i4r 和贪心解码。TP1 默认数值模式没有变化。文本 CLI 现在按 Qwen4 的非思考格式输出紧邻的 `<think></think>`。用户文本里的控制串按普通文本编码。旧模板可用 `--template legacy` 复现。历史 MTP 校准文件默认沿用旧模板。`--raw` 适合自己准备完整模板的场景。可选 `--template text-only` 会增加无工具系统消息，它无法可靠地阻止模拟工具调用。原生程序只输出 ID，测试脚本从不执行回答里的命令或代码。

```bash
export RUN="$(mktemp -d)"
# 单卡
python3 -m rcptc_native "$MODEL" "$TOKENIZER" "Write an integer addition function." \
  --cpp --ordered-qsa --fused --moe-graphs --attention-graphs --chunk 2048 --max-new 384
python3 benchmarks/native_focus.py "$MODEL" "$TOKENIZER" "$RUN/one.jsonl" --tp 1 --rounds 4 --steps 16
# 双卡
python3 -m rcptc_native "$MODEL" "$TOKENIZER" "Write an integer addition function." \
  --cpp --tp 2 --fused --attention-graphs --coalesce --chunk 2048 --max-new 384
python3 benchmarks/native_focus.py "$MODEL" "$TOKENIZER" "$RUN/pair.jsonl" --tp 2 --rounds 4 --steps 16
```

- `--bf16-index` 是独立的精度实验。原生文本 CLI 和 C++ ID 程序会同时启用固定顺序 QSA。索引的查询和块键在 RMSNorm 后舍入到 BF16，查询在 RoPE 后再次舍入，选块点积继续按 FP32 累加。主注意力的 i4r KV 保持原样。开启前要创建新会话，原有快照不能跨模式载入。不要与推测或跨层预读混用。
- `--attention-graphs` 捕获单行 QSA 投影、RoPE、KV 打包及选块前的查询投影。单卡 GDN 含递归扫描，双卡捕获前段投影、卷积和门控准备。历史和位置每步更新，重放结果复制到各自请求。动态选块、KV 追加、跨卡通信、PLE 和采样仍直接执行。
- `--coalesce` 仅适用于原生双卡。对单行的 QSA、GDN、MoE 分别合并同一阶段的跨卡拷贝。它保留完整 K 维、输出通道分片和原有数据类型。多行路径继续按原粒度传输，内部拆为单行的路径按实际行数判断。
- 独立 `rcptc-qwen4` 同样支持上述三个选项。双卡用 `--tp2`，加 `--stats` 获取各类图数量、重放次数、捕获时间和逻辑跨卡传输次数。取差值前应区分单请求耗时与实例级累计计数。短测的 `copies` 记录已扣除重复 Prefill。

#### 固定原来失败的 128K 输入

保留相同的 token ID、2K 分块和 192 步输出上限。两条命令均可去掉 `--bf16-index` 并改用新目录，取得对应的原精度对照。

```bash
python3 benchmarks/native_quality.py "$MODEL" "$TOKENIZER" "$RUN/index1" \
  --cases old --sizes 128 8192 131072 --bf16-index --attention-graphs
python3 benchmarks/native_quality.py "$MODEL" "$TOKENIZER" "$RUN/index2" \
  --cases old --sizes 128 8192 131072 --bf16-index --attention-graphs --tp 2 --coalesce
python3 tests/native_batch_gpu.py --bf16-index
python3 tests/native_batch_gpu.py --bf16-index --tp 2
```

上面的两个批处理测试从环境变量读取 MODEL。使用下节的两个外部参照，比较时提供 `"$RUN/index1" "$RUN/index2" "$RUN/control" "$RUN/iqr" --cases old`。只有原生生成命令带索引精度开关。

#### 与独立运行时对照

先在各自的可见卡范围内顺序执行。完整测试有十二个请求，包括四次从头处理约 128K。可在四条生成命令和对照命令中都加 `--cases equal --sizes 131072` 只复测标准模板的满长输入。生成目录必须是新路径。两个外部对照分别需要兼容的集成版和支持 IQR-V4 的参考引擎安装目录，另需配套权重和 PyYAML。日常原生推理没有这些依赖。

```bash
python3 benchmarks/native_quality.py "$MODEL" "$TOKENIZER" "$RUN/one" --attention-graphs
python3 benchmarks/native_quality.py "$MODEL" "$TOKENIZER" "$RUN/pair" --tp 2 --attention-graphs --coalesce
python3 benchmarks/native_reference.py "$INTEGRATED_PREFIX" "$MODEL" "$TOKENIZER" "$RUN/control"
python3 benchmarks/native_reference.py "$REFERENCE_PREFIX" /models/qwen4-35b-a3b-iqr-v4.rad "$TOKENIZER" "$RUN/iqr"
python3 benchmarks/native_quality_compare.py "$RUN/one" "$RUN/pair" "$RUN/control" "$RUN/iqr" --require-task
```

`old` 复刻旧提示，`tight` 只删除两个换行 token，`equal` 补足同长度的背景，`text` 在相同总长度内加入纯文本系统消息。比较脚本检查输入摘要、输出预算、ID、停止原因和不超过 256 步时的逐步 logits 指纹。可在四次生成时统一指定 `--max-new 384`，该长度只保存 ID 和文本。静态 AST 检查寻找双参数直接相加的 Python 函数。它不验证所有语义。加 `--require-task` 后，任何一个原生回答缺少该函数都会返回非零退出码。已知旧样本会触发此门槛。详见[对照报告](../../benchmarks/results/20261223-native-focus/README.md)。

收据检索对照使用新目录，在同样四条生成命令后各加 `--cases recall --max-new 24`，在比较命令后加 `--cases recall`。接近背景前八分之一处插入唯一的目标记录，末尾仅询问仓库收据，不给出目标编号。去掉首尾空白后必须与完整编号一致。该控制题独立评分，用于区分远距离检索和代码生成。

### 五次独立运行的一致性检查

每条命令启动独立进程。第一组单卡，第二组双卡。按顺序执行，保留同一个 RUN 目录。参考测量每次先用 128K 代码输入的前 8K，再丢弃状态，重新从第 1 枚执行 128K。8K 截断点没有完整问题，只适合作重复性探针。

```bash
RUN=$(mktemp -d)
python3 tests/native_index_gpu.py
python3 benchmarks/native_index_audit.py "$MODEL" "$TOKENIZER"
for name in tp1 repeat; do
  python3 benchmarks/native_parity.py "$MODEL" "$TOKENIZER" "$RUN/$name" --ordered-qsa --warm-prefix 8192
done
python3 benchmarks/native_triad.py "$MODEL" "$TOKENIZER" "$RUN/cpp1.jsonl" --tp 1 --window --reference "$RUN/tp1"
python3 benchmarks/native_parity.py "$MODEL" "$TOKENIZER" "$RUN/tp2" \
  --tp 2 --layout output --overlap --transport peer --ordered-qsa --warm-prefix 8192
python3 benchmarks/native_triad.py "$MODEL" "$TOKENIZER" "$RUN/cpp2.jsonl" --tp 2 --window --reference "$RUN/tp2"
python3 benchmarks/native_compare.py "$RUN/tp1" "$RUN/repeat" "$RUN/tp2" "$RUN/cpp1.jsonl" "$RUN/cpp2.jsonl"
```

另测独立 RAD 加载和无 Python 的逐 token 路径。前两种模式单卡，最后一种模式双卡。去掉 `--prefix` 可改为四条不同长度的请求，覆盖 EOS、稀疏边界和再次提交相同输入。

```bash
for mode in combined fused tp2; do
  python3 benchmarks/native_cli.py out/native/rcptc-qwen4 "$MODEL" "$TOKENIZER" \
    --mode "$mode" --prefix "$RUN/tp1.prefix.json"
done
```

下面两组命令分别在单卡和双卡进程运行。批接口测试在最后一个 QSA 层提交截断的 KV，检查整步拒绝、重试和快照恢复。长回答测试用同一 128K 问题最多生成 192 枚，先核对原来 32 步的完整 logits，再检查更长回答。该脚本只记录输出，不执行生成的内容。

```bash
python3 tests/native_batch_gpu.py --ordered-qsa
python3 benchmarks/native_continuation.py "$MODEL" "$TOKENIZER" "$RUN/tp1.0.json" "$RUN/answer1.json"
python3 tests/native_batch_gpu.py --tp 2
python3 benchmarks/native_continuation.py "$MODEL" "$TOKENIZER" "$RUN/tp1.0.json" "$RUN/answer2.json" --tp 2
python3 - "$RUN/answer1.json" "$RUN/answer2.json" <<'PYTHON'
import json, pathlib, sys
a, b = (json.loads(pathlib.Path(p).read_text()) for p in sys.argv[1:])
assert all(a[k] == b[k] for k in ('input', 'ids', 'logits', 'stop'))
print(len(a['ids']), a['stop'])
PYTHON
```

### 推测验证

另备 [RadixArk BF16 草稿权重](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2)，用 DRAFT 指向含 config.json 和 model.safetensors 的目录。保持原有主干不变。实验调用主干全词表投影，比较关闭推测、最多七草稿的直链、首个位置分叉的双路径和 MTP3。仅支持单卡贪心，不写入会话快照。

```bash
python3 benchmarks/native_dflash.py "$MODEL" "$TOKENIZER" "$DRAFT" --size 128 --limit 16
python3 benchmarks/native_dflash.py "$MODEL" "$TOKENIZER" "$DRAFT" --size 2112 --limit 16
```
