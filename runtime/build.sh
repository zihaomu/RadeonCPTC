#!/usr/bin/env bash
# Usage: runtime/build.sh /checkout/of/radiance /scratch/build /opt/radeoncptc
set -euo pipefail
repo=$(realpath "${1:?pass an upstream git checkout containing the pinned commit}")
work=$(realpath -m "${2:?choose a fresh build directory}")
prefix=$(realpath -m "${3:?choose an install prefix}")
root=$(cd "$(dirname "$0")"/.. && pwd)
export CC=${CC:-gcc-14} CXX=${CXX:-g++-14}
jobs=${JOBS:-12}
tree=$work/engine
python3 "$root/integrations/radiance/prepare.py" "$repo" "$tree"
flags=(-G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_HIP_COMPILER=/opt/rocm/llvm/bin/clang++ \
       -DCMAKE_HIP_COMPILER_ROCM_ROOT=/opt/rocm)
cmake -S "$root" -B "$work/library" "${flags[@]}" -DRCPTC_HIP=ON
cmake --build "$work/library" --parallel "$jobs"
ctest --test-dir "$work/library" -E '^gpu$' --output-on-failure
cmake --install "$work/library" --prefix "$prefix"
cmake -S "$tree" -B "$tree/build" "${flags[@]}" -DRAD_GPU_TARGETS=gfx1201 \
    -DRAD_WITH_HIP=ON -DRAD_BUILD_TESTS=OFF -DRAD_SEALKV_NATIVE=ON
cmake --build "$tree/build" --parallel "$jobs" --target radiance rad-convert \
    libr4d libgeneric libref libavx libquant qwen4exp_fp8 sealkv
python3 "$root/runtime/link.py" "$tree/build" "$prefix/bin"
bash "$root/runtime/install.sh" "$tree" "$prefix"
"$prefix/bin/radeoncptc" doctor --cpu
