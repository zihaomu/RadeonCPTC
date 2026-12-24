# RadeonCPTC Direct · Qwen4 的 C++ / HIP 执行器

[实测与差异](../../benchmarks/results/20261224-direct/README.md) · [进度表](progress.md) · [历史 ATen 对照](run.md)

`rcptc-direct` 从 RAD 文件读取 Qwen4-35B-A3B，完成整段 Prefill、增量 Decode 和贪心采样。编译和运行 ID 接口都只需 C++、HIP、rocBLAS 和本仓库内核。默认单卡，单流。旧 ATen 实验程序是单独的目标，Direct 没有回退到它的代码。现有集成版服务保持不变。

## 构建与启动

验证环境为 Linux、Radeon AI PRO R9700 32 GiB、gfx1201 和 ROCm 10.1。使用带 HIP 编译器及 rocBLAS 开发包的环境，准备 CMake 3.22 以上、Ninja 和 C++17 编译器。在仓库根目录执行以下命令。

```bash
export ROCM_PATH="${ROCM_PATH:-/opt/rocm}"
cmake -S . -B build-direct -G Ninja \
  -DCMAKE_BUILD_TYPE=Release -DCMAKE_PREFIX_PATH="$ROCM_PATH" \
  -DCMAKE_HIP_COMPILER="$ROCM_PATH/llvm/bin/clang++" \
  -DCMAKE_HIP_COMPILER_ROCM_ROOT="$ROCM_PATH" \
  -DRCPTC_HIP=ON -DRCPTC_DIRECT=ON -DRCPTC_NATIVE_ATEN=OFF \
  -DBUILD_TESTING=OFF
cmake --build build-direct --target rcptc-direct --parallel 6
build-direct/rcptc-direct --help
ldd build-direct/rcptc-direct
```

选择一张空闲卡并在当前进程中将它映射为逻辑设备 0。设置 `MODEL` 为 [CPTC4 Down、MAD Gate/Up 实验权重](../../benchmarks/results/20261222-full/README.md)，`TOKENIZER` 为与之配套的 Qwen4 tokenizer.json。普通 IQR-V4 RAD 及其他量化配方不适用于这条路径。请勿将扩展名相同视作兼容。示例文件名供替换。

```bash
export MODEL=/models/qwen4-35b-a3b-cptc4-down.rad
export TOKENIZER=/models/qwen4/tokenizer.json
export EXE="$PWD/build-direct/rcptc-direct"
"$EXE" "$MODEL" --graph --bf16-index --max-new 32 < prompts.ids
```

每行是一个已套用聊天模板的十进制 token ID 序列，空格分隔。每个请求按输入顺序返回一行 JSON。`ids` 为新增 ID，含实际采到的终止符。只允许 ID 0 到 248319。遇到非法输入、错误权重或资源不足会以非零状态退出。默认一个槽位，可常驻并逐行收发。

### 可选文本接口

若手上只有文本，安装 Python 包 `tokenizers` 即可使用下方适配器。验证时使用 0.23.3。分词、套模板和解码均在独立进程中进行。省略最后一项时从标准输入逐行读取，每行独立，整场只加载一次模型。

```bash
PYTHONPATH=python python3 -m rcptc_native.direct \
  "$EXE" "$MODEL" "$TOKENIZER" --graph --bf16-index --max-new 192 \
  '法国的首都是哪里？只输出城市名称。'
```

### 参数与边界

| 选项 | ID 程序默认值 | 作用 |
|---|---:|---|
| `--context` | 8192 | 全部请求共享的上下文页预算，向上取整成 256 token 一页。每个请求另受原始长度限制。最大参数值 262144，参数上限不代表质量验收范围。 |
| `--chunk` | 256 | 每轮最多处理的输入行数，1 至 1024。分块会影响归约形状。 |
| `--max-new` | 32 | 每个请求的生成上限，文本适配器默认 192。须满足 输入长度 + 上限 − 1 ≤ context。 |
| `--slots` | 1 | 1 至 16 个固定递归状态槽。多槽适合已备好的离线输入文件，读取下一行时可能阻塞。 |
| `--graph` | 关 | 每槽首次增量解码捕获一次整步 HIP Graph，之后用新位置、ID 和页表重放。 |
| `--bf16-index` | 关 | QSA 索引计算使用 BF16 舍入，KV 仍为 i4r。实测报告显式打开。 |

128K 输入配 192 个输出时可用 `--context 133120 --chunk 512 --max-new 192`。输入恰好填满窗口时仅能返回最后一次 Prefill 已算出的首个 token。

## 数据流和资源归属

设计参考 [FreeToken a869142](https://github.com/zihaomu/FreeToken/tree/a869142c42fe2c2aa44831b431b0beff92e91129/python/freetoken) 中的请求表、线性状态池、分块调度和图输入缓冲区。这里独立实现对应的 C++ 数据结构，执行时无需 FreeToken、Radiance 服务或 Python 模型对象。

| 参考设计 | Direct 的实现 |
|---|---|
| `scheduler/table.py` | [Pool](../../src/direct/pool.hpp) 发放槽号和逻辑页映射。预留最坏输出所需页，页不足时让已接纳请求继续推进。 |
| `kvcache/linear_state_pool.py` | [Runner](../../src/direct/engine.hpp) 把 30 个 GDN 递归矩阵、卷积历史和 PLE 历史按槽隔离。复用前清零递归历史，旧 KV 由新请求的位置边界隔离。 |
| `scheduler/prefill.py` 和 `decode.py` | [离线循环](../../src/direct/main.hip) 每次推进一个输入块或一个新 token。请求结束后槽位可立即复用，输出按输入顺序提交。多槽按轮次交错，仍在一个流上串行执行。 |
| `engine/graph.py` | 每槽固定设备指针、共享临时区。图中包含 40 层、末端投影和 GPU argmax。PLE 选行、输入上传、结果 ID 回读和同步在图外。 |

[加载器](../../src/direct/weights.hpp) 将稠密投影一次展开成 BF16，大部分路由专家仍保留 4 bit。预留 23 GiB 权重区，当前模型实际占用约 20.44 GiB。另有 KV 页池、状态池、算子临时区和 ROCm 库开销。PLE 大表保留在主机文件映射中，每 token 选 16 行，合计 2048 个 BF16 值传给 GPU。冷页缺失会影响实际延迟。

多行稠密投影使用 rocBLAS，单行使用 wave32 GEMV。[MoE](../../src/direct/moe.hpp) 在 GPU 上完成 top-8、分桶、量化、专家投影和合并。多行走已有的 WMMA 路径，单行使用有符号整型点积内核。受保护专家保留 BF16。[QSA](../../src/direct/attention.hpp) 每四个 token 形成一组，超过 512 个完整组后取分数最高的 512 组，同分优先早期位置，末尾未成组的 token 保持可见。

## 验证与未覆盖范围

将构建参数中的 `BUILD_TESTING` 改为 `ON` 并构建全部目标，可在空闲 GPU 上运行 `ctest --test-dir build-direct --output-on-failure`。仓库的完整测试套件额外需要 Python。单独构建和使用 ID 程序无此要求。固定模型复测命令见[实测报告](../../benchmarks/results/20261224-direct/README.md)。

这个版本支持 TP1、贪心和离线交错请求。尚未接入 TP2、MTP、DFlash2、跨请求共享前缀、SSD 快照、并行批量前向或 HTTP 服务。旧路径的数值对齐、恢复能力及吞吐数据不能沿用到这里。
