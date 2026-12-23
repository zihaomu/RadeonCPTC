# Qwen4 speculative decoding experiment

[实测报告与逐条数据](../results/20261223-dflash2/README.md)

This benchmark keeps the RadeonCPTC Qwen4-35B-A3B trunk, including the 10,230 CPTC4 Down experts and ten protected Down experts. Each service uses two gfx1201 cards, one sequence, i4r KV, no prefix cache, a 1,048,576-token allocation and a 2,048-token prefill chunk. The experimental engines stay outside release packaging. Use them only with this Qwen4 model and these options.

| Arm | Weights | Proposal | Selector | WHT6 threshold |
|---|---|---|---|---:|
| O | original | off, greedy reference | — | 128 KiB |
| A | original | MTP3 | serial | 128 KiB |
| B | independent copy | DFlash2, seven drafts | chain | 128 KiB |
| C | same copy | DFlash2, adaptive fork with deferred verification | generic | 128 KiB |
| K | same copy | C | specialized | 128 KiB |
| W | same copy | C | generic | 32 KiB |
| D | same copy | C | specialized | 32 KiB |

## What the fork tests

The pinned implementation of Qwen4 has QSA, recurrent GDN state and PLE history. Its sparse attention layers use a chain verifier. The dense tree operator is excluded for a QSA selector in `arch/common/rad_block_attn_gated_q.h`. Simply setting a larger draft count would not validate sibling paths.

C grows a conditional branch in the HIP selector. It takes the first of positions 0–5 with a distinct runner-up less than 1.75 score units behind the leader. It scores one successor from that alternative predecessor using the same rank-256 bilinear model. The normal seven proposals go through the usual target pass. Only if the target accepts the prefix and actually emits that alternative at rejection can its successor compete with the next proposal. It replaces the new first draft only if its quantized score gap beats the fresh gap by more than 64/256. That token still has to pass target verification. A changed proposal discards stale descendants. The slot checks context progression, verify length and ownership. The patched slot code repurposes spare parent entries and assumes this specific chain configuration.

This is a deferred tree experiment. At most eight tokens can be committed in one round. No sibling receives parallel target verification, so it cannot measure the benefit of a full same-round Adaptive Tree. The count logged every 32 proposal rounds includes warmups and all requests on that server. A reroot means the alternate matched, and a change means the first proposal actually changed. Neither event guarantees an additional accepted token.

D instantiates the 7-position, top-16, rank-256 selector with compile-time constants in both HIP entry paths. A device marker distinguishes the specialization. D also brings a full 8 × 2,048 × 2-byte residual into the lossy WHT6 regime. This may change target numerics. Per-message bus traffic and GPU overlap were not measured. K and W isolate these two changes. This trial does not implement an SDMA transport.

## Build and verify

Use the [normal pinned build](../../docs/runtime.md) for O, A and B. Set `BASE` to its install prefix, `REPO` to a Radiance checkout containing `5a82446fe12c2f2e0b0cd4c9d87d6bc9dbd713c9`, and `WORK` to an existing scratch directory. Use the ROCm 10.1 environment with GCC 14 and gfx1201 support. The two [Apache-2.0](../../LICENSE) patches apply after the normal adapter. The original run incrementally rebuilt the affected translation units. These commands give separate clean builds.

```bash
p=benchmarks/dflash2
bash "$p/build.sh" C "$REPO" "$WORK/tree"
bash "$p/build.sh" D "$REPO" "$WORK/opt"
```

Start from the [full CPTC4 Down checkpoint](../results/20261222-full/conversion.md) in `MTP`. Use the same BF16 source and calibration directory as its conversion. Obtain the [RadixArk draft](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2/tree/162f0a55c9d0649a91eaf7d4514df15f6c5c95c8) in `DRAFT`. The first eight quantization rules are from the pinned Qwen4 IQ5R DFlash2 example. The draft projections are int8 with FWHT128 and the screening head is 2-bit.

```bash
echo "50dd263ecee4e8e8ec26c1a7c3d3b9630450305483c35cad2f4b60cb7ad3dc9d  $DRAFT/model.safetensors" | sha256sum -c -
home="$BASE/share/radeoncptc"
cat "$p/df2.recipe" "$home/quant/qwen4.recipe" > "$WORK/combined.recipe"
export CPTC_LUT="$home/quant/cptc.lut" CALIB
DF="$WORK/cptc-df.rad"
"$BASE/bin/rc-convert" --home "$home" --max-ctx 131072 --recipe "$WORK/combined.recipe" \
    --large-f32-bytes 2097152 --gpus 0 --reuse "$MTP" --draft-model "$DRAFT" "$BF16" -o "$DF"
python3 "$p/trunk.py" "$MTP" "$DF"
```

## Reproduce the comparison

Select and reserve two idle cards outside the script. Run from the project root with Python 3 and PyYAML. Use a private checkout of [BetterBench 26.12.1.1](https://github.com/GGZ14/BetterBench/tree/9690bc07f5030221b7bdd40b9ff63a5f1d827a15) in `BB` with its dependencies installed. For this paired experiment only, change the first `rng = random.Random()` in `betterbench/runner.py` to `rng = random.Random(20261223)`. This repeats unique per-request nonces across services. The client sampling seed is 0. BetterBench quick mode is exploratory. Never compare its weighted score directly to a fixed-context median or claim a leaderboard result.

```bash
unset FREETOKEN_IQR_CPU_PANEL RADIANCE_HOME
export OMP_NUM_THREADS=12 OPENBLAS_NUM_THREADS=2
OUT="$WORK/results"
run_arm() {
    local arm=$1 trial=$2 bin=$BASE weights=$DF
    case $arm in
        O|A) weights=$MTP ;;
        C|W) bin=$WORK/tree/prefix ;;
        D|K) bin=$WORK/opt/prefix ;;
    esac
    python3 "$p/run.py" "$arm" "$trial" "$OUT" "$bin" "$weights" --betterbench "$BB"
}
for arm in A B C D; do run_arm "$arm" 1; done
run_arm A 2
for arm in C D B A; do run_arm "$arm" bb; done
run_arm O check
for arm in A B D C; do run_arm "$arm" bb2; done
for arm in C K D W; do run_arm "$arm" control; done
python3 "$p/analyze.py" "$OUT" "$WORK/measurements.json"
```

The first block uses greedy synthetic tasks with a 256-token limit and natural EOS. The short tasks cover two seeds each of Chinese, English, retrieval and code. The near-1M set uses only zh211 and code212. Each BetterBench block precedes a separate 8K repeat. Four short greedy probes are replayed in reverse order to detect slot reuse problems. The analyzer replays the saved SSE data, validates cache and speculative counters at the actual depth, matches input hashes and reports ratios as second over first. A required-item pass checks strings and numbers in the answer. It cannot establish semantic quality or equivalence to unassisted decoding. The raw run directory contains completions and local logs and should stay private.

The reverse-order short run and the unassisted reference also request top-eight log probabilities in separate untimed completions. The first differing token has the same prefix on both sides. Check that diagnostics reproduce ordinary greedy IDs and that the selected token ranks first on each side. Changes in rank at that point require investigation before rollout. Streaming gaps are between token-bearing updates, which may contain several tokens.
