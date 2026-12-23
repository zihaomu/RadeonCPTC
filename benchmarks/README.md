# Reproduce the speed comparison

## Operator

Use the HIP build in the project README and both [host exports](../integrations/radiance/README.md). Choose one idle gfx1201 device via HIP visibility. Compile after building the native host. The microbenchmark needs the host ABI for its two controls.

```bash
unset CPTC_RDNA_REG
bash benchmarks/build-down.sh out/native
build-hip/down out/stock/build/radiance_home/kernels/libr4d.so \
  out/native/build/radiance_home/kernels/libr4d.so > out/down.txt
python3 benchmarks/kernel_summary.py out/down.txt
```

- A calls the stock W4NL plugin. N calls the integrated CPTC plugin. S calls the independent RadeonCPTC HIP library with device-side routing. The measured interval includes any map kernels. Sorting, transfers, allocation, top-k, reduction and the rest of the graph are outside the interval.
- This is synthetic input with 256 experts, N=2048, K=256, top-8 and 32 rotating expert pointer tables. It is a throughput comparison. A and N have different formats and unrelated numerical values. N and S receive the same CPTC planes. Their output check compares every element for ten shapes on the initial pointer table, before timing that shape. Use the scalar test for correctness against an independent implementation.
- Default routing samples eight distinct experts without replacement per token. To replay a specific routing trace, append a file containing 2048×8 little-endian int32 expert IDs. The same file must be used for all arms. Model-derived traces stay local.
- Shapes 1, 4, 257 and 2048 count **tokens**, each producing eight routed rows. Use two warmups and nine timed rounds, rotate the three launch orders, time 32 launches with HIP events per round and divide by 32. Report medians of per-round latency ratios. Microseconds from device events cannot be added to request wall time.

## TP2 service

Stop other applications on the selected pair. Use Python 3 and PyYAML. Provide the official IQR-V4 model and a compatible CPTC16Q5 Down checkpoint. Each suite starts fresh servers on loopback in A, N, N, A order. The harness writes output to a fresh directory per start and refuses to replace existing data. Run both suites for a complete report. The long suite may be run on another pair, but keep both arms of each suite on its own fixed pair.

```bash
unset FREETOKEN_IQR_CPU_PANEL CPTC_RDNA_REG
args=(--stock out/stock/build --native out/native/build \
  --baseline "$IQR_MODEL" --candidate "$CPTC_MODEL")
python3 benchmarks/serve.py short out/run "${args[@]}"
python3 benchmarks/serve.py long out/run "${args[@]}"
python3 benchmarks/summarize.py out/run > out/results.json
```

The short suite uses 16 synthetic tasks at 8K and 128K in four families. The long suite uses two tasks at 8K and 1,048,256 tokens. Its 8K control stays separate. The 1,048,576 token limit leaves 320 tokens for generation and scheduling. Both arms use batch 1, TP2 WHT6, MTP3, i4r KV, 2048 chunks, prefix cache off, greedy sampling, natural EOS with a 256-token cap. A checksum prompt warms 8K. The short suite also warms 32K and 128K. No near-1M warmup is hidden in the report.

The client saves request metadata and SSE events, checks token counts, EOS, cache misses, preemptions and per-position MTP statistics. The report requires complete pairs with equal prompt hashes. Optional `--reference previous-run` compares per-arm output hashes, lengths and speculative counts to a prior run with the same model. Never require identical answers between two different quantizations.

Prefill and decode are server-reported tokens/s. TTFT is the server's first-token time. E2E uses the client monotonic clock from submission to end of the SSE stream and excludes tokenization, warmup and startup. It includes differences in natural completion lengths. Ratios are medians of paired rates N/A and paired inverse wall time A/N. Median rates divided after aggregation can give different numbers. The 95% paired bootstrap intervals resample prompts 10,000 times with a fixed seed. They omit between-machine and between-start drift. The two near-1M pairs are descriptive and have no confidence interval.

Append `--padded` to the Down command to test host-style inter-expert strides in S. This changes only the storage pitch. All three arms keep their own weight allocations.

**Working-set correction.** The initial S measurement used a double-length physical weight bank to simplify wraparound. The stock and integrated arms used one bank with pointer rotation. The current benchmark uses `rcptc_create_indexed` to rotate over 256 physical experts for every arm. Indices and operands stay fixed. This correction primarily affects cache reuse. It does not change the decode arithmetic or the hosted service. Avoid comparing the old doubled-bank result to a single-bank control as a kernel speed claim.

## Built-in engine, cache and TP controls

Run the same paired service suite with `--native` pointing to the installation prefix. The harness recognizes both the installed executable and the earlier integration build. Inspect the log to verify the intended program. The additional `extended` suite uses en213 and find214 near 1M, with an 8K control per start, in identical A–N–N–A order. Keep it separate from the first two pairs when the binary changes. Each output directory must be new.

```bash
python3 benchmarks/serve.py extended out/extra --stock "$STOCK/build" --native "$PREFIX" \
  --baseline "$IQR" --candidate "$MODEL"
python3 benchmarks/summarize.py out/extra --suite extended
python3 benchmarks/cache.py "$PREFIX" "$MODEL" out/kv-screen
python3 benchmarks/depth.py --prefix "$PREFIX" --host "$ADAPTER/build" \
  --model "$MODEL" --out out/depth
```

`depth.py` replays four prompts forward and backward at MTP0 and MTP3. The optional `--deterministic` pins the initial placement and selects deterministic kernel options where available. It does not guarantee equality across batch shapes. Pass `--kv bf16` to repeat with BF16 KV. The comparison file uses zero-based positions and JSON null for identical outputs.

The following diagnostics require external research inputs. The first reads QSL1 captures. Only the oldest selected 128 tokens are compressed. The second reads calibrated per-expert B.bin and B.json sidecars, verifies the 65,536-entry offline LUT, cuts both Gate and Up rows for each rank, cuts the matching Down columns and reassembles the routed output. Only the second test needs two visible gfx1201 cards.

```bash
OMP_NUM_THREADS=16 python3 benchmarks/kv.py "$PREFIX/bin/rcptc" "$TRACES"/*.kvq
python3 benchmarks/rank_replay.py "$SAMPLES" "$PREFIX/lib/librcptc_hip.so"
```

## Check the numerical release criteria

To compare an installed engine, pass its prefix as `--native` to `serve.py`. Use the same stock build and fixed model files in both suites. Keep runs from different executables in separate directories. To audit one complete pair of suites, pass its combined JSON and the quality record for the same checkpoint.

```bash
run=benchmarks/results/20261222-runtime
python3 benchmarks/acceptance.py "$run/service.json" "$run/quality.json"
```

The auditor recomputes the paired summaries, checks the three medians at each length and flags missing or inconclusive speed intervals. It tests the upper bound of the KL ratio and the lower bounds of the top-1 and GSM8K differences. Differences use fractions of one. Add `--require` for a nonzero exit if any median misses the target, a speed interval is inconclusive or a quality bound misses its budget. The numerical check does not cover reproducibility of calibration, MTP rollback, model provenance or sustained operation. Review those separately against the [release plan](../docs/plans/v1.0-production.md).

## Fresh checkpoint audit

Use the same host and a private scratch directory with enough room for the per-tensor inventories. The two inputs must have identical logical names and shapes.

```bash
python3 benchmarks/checkpoint_diff.py "$ASSEMBLED" --save out/b.json >out/b-layout.json
python3 benchmarks/checkpoint_diff.py "$FRESH" --reference out/b.json --save out/c.json >out/compare.json
```

The audit first runs the deep directory and codebook checks. It hashes the logical bytes of each plane separately, so a changed offset or padding does not count as a changed weight. Payload identity and encoding descriptor identity are separate tests. File bits per element include metadata and alignment. The denominator is the sum of logical RAD tensor sizes including the draft and n-gram table. It can differ from the model name's nominal parameter count. See the [validation plan](../docs/plans/full-checkpoint-validation.md).

## Paired quality

Use Python 3.11+, PyYAML, NumPy and CPU PyTorch for the holdout calculation. Keep the scored material and prompts outside the source tree. All three paths must use identical target positions. The teacher directory holds `teacher.f32` (row-major full-vocabulary BF16 model log probabilities stored in FP32), `teacher.json` (ordered document names, positions, vocab, size and token hash) and the 32-document `corpus.jsonl`. A and B below refer to the existing IQR and assembled-model records. Keep an independent output path per run. Capturing C requires two allocated GPUs.

```bash
python3 benchmarks/teacher.py record "$PREFIX" "$FRESH" "$TEACHER/corpus.jsonl" out/record-C
python3 benchmarks/teacher.py score "$TEACHER" "$RECORD_A" out/record-C \
  --assembled "$RECORD_B" >out/holdout.json
```

The evaluator restores the 16 highest FP32 log probabilities over the FP16 tail and normalizes the full row. It rejects token hash, document, shape and score-offset mismatches. Each interval uses 5,000 paired resamples of documents stratified by family. Candidate KL is divided by control KL. Top-1 and NLL use candidate minus control.

For GSM8K, point `DATA` to the local directory with the original train and test JSONL files. The script verifies both files and the five-shot prefix by digest. Run the commands below on separately allocated pairs, or sequentially on the same pair. Each server handles one request at a time. The scorer accepts one or more JSONL files per arm and rejects duplicated or missing question IDs. The strict score requires the first answer after `#### ` to match and the model to stop naturally. Only the test question and five training demonstrations are included in each prompt.

```bash
python3 benchmarks/gsm8k.py "$DATA" run "$PREFIX" "$FRESH" out/gsm-c0 --part 0 --parts 2
python3 benchmarks/gsm8k.py "$DATA" run "$PREFIX" "$FRESH" out/gsm-c1 --part 1 --parts 2
python3 benchmarks/gsm8k.py "$DATA" score --iqr "$GSM_A" --assembled "$GSM_B" \
  --candidate out/gsm-c{0,1}/responses.jsonl >out/gsm.json
```

Without the two part arguments, a single invocation covers the entire split. Include the matching program digest, model SHA-256 and hardware in the report. The JSONL contains model output and should stay private.

Use the recipe check on a private inventory from the same checkpoint. It expects the pinned Qwen4 mixed layout. It checks all 40 trunk blocks and the draft block, then hashes each protected slice independently from the original BF16 shard. Keep the manifest and inventory together to retain provenance.

```bash
python3 benchmarks/verify_recipe.py "$BF16" "$PREFIX/share/radeoncptc/quant/qwen4.recipe" out/c.json
```

## Qwen4 speculative decoding

[Isolated DFlash2 study](dflash2/README.md) covers the CPTC4 Down checkpoint, MTP3, seven block drafts, deferred adaptive branches and separate communication and HIP controls.

[Same-step binary verification](native_tree/README.md) includes the TP2 selector fusion, cross-depth math controls, and mandatory sibling-isolation checks for the [Qwen4 experiment results](results/20261223-native-tree/README.md).
