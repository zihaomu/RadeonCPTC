# Qwen4-35B-A3B integration

This adapter uses Radiance for model loading, sorting, attention, KV management, TP, generation and serving. The fused Down projection includes the same [wave core](../../src/hip/cptc4.inl) as the independent HIP library. It requires gfx1201, two ranks, sorted A8 rows, two expert classes and 2048×256 rank-local projections. The initial workload uses MTP3 with i4r KV. CPTC here compresses **weights**.

## Build from clean sources

Run from the RadeonCPTC root. Use Linux, Git, GNU tar, Python 3, GCC 14, ROCm with gfx1201 support, CMake and Ninja. Both exports use commit `5a82446fe12c2f2e0b0cd4c9d87d6bc9dbd713c9`. Local modifications in the source checkout are ignored. The exports must be new directories. Use the same compiler and flags for both arms.

```bash
set -eu
mkdir -p out
git clone --filter=blob:none --no-checkout https://github.com/zihaomu/radiance.git out/source
git -C out/source fetch origin 5a82446fe12c2f2e0b0cd4c9d87d6bc9dbd713c9
python3 integrations/radiance/prepare.py out/source out/native
python3 integrations/radiance/prepare.py out/source out/stock --stock
export CC=gcc-14 CXX=g++-14 JOBS=12
bash integrations/radiance/build.sh out/native
bash integrations/radiance/build.sh out/stock
```

The native export recognizes a validated 63-byte table and an 8-byte scheme marker. Load-time repacking reverses word bits and splits the 16-row tile into two planes. The IQR launch checks the scheme bit and rejects unsupported shapes. Leave `CPTC_RDNA_REG` unset for the tested shared-memory lookup path.

## Calibrated conversion

If you have the existing CPTC16Q5 Down model, skip conversion. Otherwise supply a Qwen4-35B-A3B BF16 checkpoint and matching RADGRAM2 calibration directory. Checkpoint and calibration data are external inputs. A stock IQR model cannot restore the original BF16 weights. The generated rules preserve the ten protected BF16 experts, the MTP block 40 and all unrelated IQR-V4 formats. They change the 10,230 remaining routed Down projections in blocks 0–39. The LUT is for the offline GPTQ search. Inference stores only the compact table and marker.

```bash
: "${BF16:?set the BF16 directory}" "${CALIB:?set the RADGRAM2 directory}"
export CALIB
python3 integrations/radiance/recipe.py out/native out/quant
export CPTC_LUT="$PWD/out/quant/cptc.lut"
export RADIANCE_HOME="$PWD/out/native/build/radiance_home"
convert=("$PWD/out/native/build/bin/rad-convert" --max-ctx 131072 \
  --recipe "$PWD/out/quant/qwen4.recipe" "$BF16" -o "$PWD/out/qwen4-cptc.rad")
"${convert[@]}" --plan-only
# Run on the conversion machine with sufficient disk, memory and calibrated inputs.
"${convert[@]}"
```

The 128K declaration bound limits conversion scratch requirements. Serving uses the separate configuration below. The new recipe passed a full plan for 22,149 tensors. Re-encoding experts (0,0), (11,77) and (39,23) from BF16 with calibration reproduced the existing model's packed codes and scales byte for byte. End-to-end measurements use the existing calibrated checkpoint. A second full model conversion was not performed.

## Serve

Use an idle pair visible to HIP. The example needs two 32 GiB R9700 cards and sufficient RAM for the 32 GiB expert pool plus runtime overhead. Edit `model` and `radiance-home` in a local copy of [qwen4.yaml](qwen4.yaml) to match your system. The sample below generates that copy with PyYAML and binds to loopback.

```bash
unset FREETOKEN_IQR_CPU_PANEL CPTC_RDNA_REG
export CPTC_MODEL="$PWD/out/qwen4-cptc.rad"
export RADIANCE_HOME="$PWD/out/native/build/radiance_home"
python3 - <<'PY'
import os, yaml
from pathlib import Path
cfg = yaml.safe_load(Path("integrations/radiance/qwen4.yaml").read_text())
cfg["server"]["radiance-home"] = os.environ["RADIANCE_HOME"]
cfg["models"]["qwen4"]["model"] = os.environ["CPTC_MODEL"]
with open("out/serve.yaml", "x") as f:
    yaml.safe_dump(cfg, f)
PY
out/native/build/bin/radiance --config out/serve.yaml --check
out/native/build/bin/radiance --config out/serve.yaml
```

Use a second terminal for a request.

```bash
curl --fail http://127.0.0.1:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"qwen4","messages":[{"role":"user","content":"Explain trellis coding."}],"max_tokens":128,"temperature":0}'
```
