# Direct · 单卡 Qwen4 对照实验

[构建和使用](../../../docs/native-engine/direct.md) · [分项数据](measurements.json) · [复测脚本](../../direct.py)

2026-12-24，Radeon AI PRO R9700 32 GiB，ROCm 10.1，Qwen4-35B-A3B，CPTC4 Down、MAD Gate/Up，i4r KV，BF16 QSA 索引，贪心，关闭推测解码。Direct 代码为 `7f230b1`，复测脚本为 `a206ea9`。ATen 对照来自前一版本，使用同一份 RAD 和同一批输入。两个版本均为本地 C++ 进程，不经过 HTTP。集成版 MTP3 的结果另见[独立记录](../20261223-tp1/README.md)。

## 128 token 短输入，Batch 1

| 执行路径 | Prefill tok/s | Decode tok/s | 首 token | 端到端 |
|---|---:|---:|---:|---:|
| ATen，开启已有局部图和融合 | 429.05 | 16.20 | 298.34 ms | 2209.90 ms |
| Direct，逐算子提交 | 492.87 | 41.54 | 259.70 ms | 1006.36 ms |
| Direct，整步 HIP Graph | 494.85 | **43.96** | 258.67 ms | **971.85 ms** |

同一张卡上依次运行，模型常驻，分块上限 256，输出 32 枚。取 11 条请求中第 2、3、4、11 条的中位数，四条输入 ID 完全相同。第 1 条用于预热。每个指标单独求中位数。首 token 包括请求状态初始化、输入处理和首个贪心结果，排除进程启动、加载权重、文本编解码和网络。Decode 分子为生成数量减 1。Direct 首次建图耗时 4.41 ms，计入首条请求的 Decode。

Direct 开图的短输入 Decode 为对照的 2.71 倍，端到端耗时约为原来的 44%。在 Direct 内开图相对关图提高约 5.8%。迁移也改变了内核、归约顺序、KV 写入、状态复用和采样。实验没有将时间拆分到每项改动，不能把全部差异归给 ATen。两个版本的输出长度一致，生成内容可能不同，因此实际专家路由也可能不同。

## 8K 和 128K，Batch 1

分块上限 512，输出上限 192。以下逐条列出，样本数不足以外推在线服务性能。

| 输入和任务 | Prefill tok/s | Decode tok/s | 首 token | 端到端 | 输出和判定 |
|---|---:|---:|---:|---:|---|
| 8K 加法函数，首次 | 725.00 | 36.27 | 11.30 s | 14.83 s | 129，EOS，通过 |
| 8K 回执码 | 609.34 | 42.29 | 13.44 s | 13.61 s | 8，EOS，通过 |
| 8K 加法函数，复用槽位 | 751.57 | 42.24 | 10.90 s | 13.93 s | 129，EOS，通过 |
| 128K 加法函数，安装版 | 701.34 | 40.77 | 186.89 s | 191.57 s | 192，达到上限，函数通过 |
| 128K 回执码，早期 WMMA 版 | 669.36 | 36.84 | 195.82 s | 196.01 s | 8，EOS，通过 |

128K 加法题另外在采用 WMMA 单行投影的早期 Direct 版本上测了一次，Prefill 为 704.32 tok/s，Decode 为 34.00 tok/s，已生成加法函数，解释部分在 192 枚预算处截断。最终安装版与早期版本在这题的全部 ID 和停止原因一致。128K 检索来自早期版本的同一进程。下方命令在当前版本上重复两题，不能用于重建早期版本的速度。

加法题检查 Python AST 是否包含双参数函数并返回两者之和，不执行模型生成的代码。检索题要求输出严格等于 `MINT-4073`。检索只生成 8 个 token，速度样本很短。8K 两次加法回答的 129 个 ID 全部相同。没有基于这些合成题宣称通用精度达标。

## 一致性与边界

- 单槽开图、单槽关图、双槽交错的 11 条请求，输出 ID 和停止原因全部一致。每条测试都检查实际重放次数。双槽复用同一张卡、一个按序执行的流。
- 与 ATen 完全一致的有 5/11 条。去重后共 7 个输入，其中 5 个一致。128 token 旧模板加法题重复 5 次，均在第 9 个输出 ID 分歧。2112 token 加法题在第 7 个 ID 分歧。早期分歧在稀疏选块阈值之前就能出现，仍需逐层检查。
- 算术、中文首都问答和 2112 token 检索返回预期答案。短代码及矩阵乘法问题只比较 ID。旧程序也不是高精度真值。
- 本地带 GPU 的 CTest 共 22 项通过。新增用例检查空闲页回收、错误预算、稀疏选择的并列分数和尾部、单行整数点积结果与 WMMA 的 BF16 输出，以及计时分母。独立安装使用 `BUILD_TESTING=OFF`，禁用 CMake 对 Python3 和 Torch 的查找。安装后的可执行文件通过文本适配器的双请求测试，动态链接列表不含 libtorch、ATen、c10、libpython 和 Radiance。
- 权重文件 SHA-256 为 `b5f2c17e681020c5d3ca88e9cfd86eee15b0bd9f24d832680a9359877d6c40be`，ROCm 项目镜像 SHA-256 为 `81ecc42c4215f48f19da0afd96deff692ee6da6799c907a3172d5dbc967d4298`。每项模型测试都在单张 R9700 上执行，同机可能存在使用其他卡的独立作业。

## 复测

从项目根目录运行，先按[构建说明](../../../docs/native-engine/direct.md)准备可执行文件、模型和 tokenizer。使用新目录，避免混入旧输出。可选的 `ATEN_EXE` 仅用于生成对照，需要其原有 ROCm PyTorch 环境。

```bash
set -eu
export PYTHONPATH=python
d=$(mktemp -d)
python3 benchmarks/direct.py prepare "$TOKENIZER" "$d"
if [ -n "${ATEN_EXE:-}" ]; then
  "$ATEN_EXE" "$MODEL" 32 256 --bf16-index --moe-graphs --attention-graphs \
    --fused --stats < "$d/suite.txt" > "$d/base.jsonl"
fi
"$EXE" "$MODEL" --bf16-index --graph < "$d/suite.txt" > "$d/graph.jsonl"
"$EXE" "$MODEL" --bf16-index < "$d/suite.txt" > "$d/eager.jsonl"
"$EXE" "$MODEL" --bf16-index --graph --slots 2 < "$d/suite.txt" > "$d/slots.jsonl"
"$EXE" "$MODEL" --bf16-index --graph --chunk 512 --max-new 192 --context 8448 \
  < "$d/eight.txt" > "$d/eight.jsonl"
"$EXE" "$MODEL" --bf16-index --graph --chunk 512 --max-new 192 --context 133120 \
  < "$d/long.txt" > "$d/long.jsonl"
python3 benchmarks/direct.py score "$TOKENIZER" "$d"
```

不提供八千或长窗口的 JSONL 文件时，仅判定已提供的窗口。脚本对复测分歧和任务失败返回非零退出码，与 ATen 对照的差异单独列示。
