#!/usr/bin/env bash
set -euo pipefail
src=${1:?pass the directory exported by prepare.py}
cmake -S "$src" -B "$src/build" -G Ninja \
  -DRAD_GPU_TARGETS=gfx1201 -DRAD_WITH_HIP=ON -DRAD_BUILD_TESTS=OFF \
  -DCMAKE_BUILD_TYPE=Release -DCMAKE_HIP_COMPILER=/opt/rocm/llvm/bin/clang++ \
  -DCMAKE_HIP_COMPILER_ROCM_ROOT=/opt/rocm
cmake --build "$src/build" --parallel "${JOBS:-12}"
