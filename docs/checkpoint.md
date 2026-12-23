# Qwen4 experimental checkpoints

The 1.0.0-dev package reads and writes RAD v2. Existing IQR-V4 and the CPTC16Q5 Down variant can be compared without changing the tokenizer, metadata or draft block. RCPTC v1 describes a single tensor for kernel development.

**Model weights remain experimental.** The [independent runtime proposal](native-runtime.md) leaves the checkpoint, recipe, codebook, protected experts and future container open. A digest identifies the input to one experiment. Changing weights requires fresh quality measurements and invalidates reuse of prior KV snapshots unless compatibility is verified.

* The source inventory checks the sharded Safetensors index, tensor extents and 40 pairs of BF16 expert banks. The expected Down bank is 256 × 2048 × 512. Gate/Up is 256 × 1024 × 2048.
* Offline calibration uses a local Qwen4 BF16 checkpoint with a compatible tokenizer under `tokenizer-compat/` and a Parquet corpus with a chat messages column. Keep evaluation data separate. The input ID file, reference logits and `bf16-grams/complete.json` identify the calibration run. The converter checks the 82 pooled RADGRAM2 matrices. Per-expert Down statistics are optional.
* The packaged GPTQ recipe changes the non-protected Down tensors in the trunk. Each one holds 524,288 code bytes, 2,048 FP32 row factors, the 63-byte table, an eight-byte algorithm marker and four FP32 column factors. Gate/Up keeps MAD, ten protected Down experts keep BF16, and block 40 keeps its original recipe. Runtime dispatch checks the marker and table before repacking.
* `inspect` checks the format version, ranges, ordering, plane coverage, supported schemes, expert count, shapes and CPTC plane sizes. `--deep` also reads the tables and scales. Use `--expect SHA256` against a trusted external digest for full payload integrity. Structural validation alone cannot authenticate a checkpoint. This reader targets the Qwen4 profile and is intentionally narrower than the general upstream converter.
* `quantize --resume` uses the converter journal for an interrupted write. Keep the same source, calibration and recipe. Verify the final digest before promoting a model. Never write to the source path.

## Import the original research run

The optional cache importer is specific to the original BF16-calibrated run. It accepts the official IQR-V4 parent, a directory of verified `blk.L.ffn_down_exps.E.weight` binary sidecars with matching `.json` manifests, and a new path. Each sidecar contains packed codes, row factors and group factors in that order. Only tensor data from this run is accepted. The parent alone does not carry enough information to requantize from BF16.

```bash
radeoncptc assemble "$IQR" "$DOWN_CACHE" "$OUTPUT"
radeoncptc inspect "$OUTPUT" --deep --expect 9fc70c50ac001b67e9a0ca769325d5399438123b030e562deaae46c14380700d
```

Assembly validates the parent and all sidecars, streams unchanged planes, rebases vocabulary offsets, and verifies the complete temporary file before publishing it with a no-overwrite hard link. The output is byte-for-byte the research checkpoint, including its historical metadata. The cache and model are external and are excluded from the repository and container.

## Full conversion on gfx1201

The [BF16 conversion report](../benchmarks/results/20261222-full/conversion.md) compares all tensor descriptors and planes against the assembled file. A full encode applies the recipe to the source weights, including the draft. The recipe matches the assembled model but the resulting payload can change. The verifier checks 20,992 expert assignments, including the ten protected pairs against the BF16 source. Keep the digest of the output you actually deploy.

## Resume identity

Real conversion writes an adjacent `.inputs.json` manifest before starting the converter. It hashes the indexed BF16 shards, index, pooled and individual Gram binaries, recipe, LUT and converter. This reads the full source once. Preserve both the manifest and the native journal when resuming. Fresh calibration from identical input IDs can change floating-point accumulations. Mixing artifacts from two calibrations is unsafe even when the sample seed and tensor shapes match. A plan-only run checks metadata and writes neither model nor manifest.

The converter only journals finished weights from its large-weight queue. Its upstream default threshold of 32 MiB misses both a 4 MiB Qwen4 Down projection and an 8 MiB Gate/Up projection, measured as FP32. RadeonCPTC sets `--large-f32-bytes 2097152` so both are covered. The queue uses a strict greater-than comparison. This changes scheduling and adds synchronization on completed writes. Unfinished work and smaller weights can still be recomputed. The threshold is included in the input manifest. To continue a write created before this change, retain the original program and manifest, or start a separate output with the new version.
