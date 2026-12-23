#!/usr/bin/env bash
# Build an isolated, single-purpose C or D engine. Do not install over a normal release.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
root=$(realpath "$here/../..")
arm=${1:?choose C or D}
repo=$(realpath "${2:?pass a checkout with the pinned Radiance commit}")
work=$(realpath -m "${3:?pass a new temporary directory}")
case $arm in C|D) ;; *) echo "choose C or D" >&2; exit 2 ;; esac
mkdir "$work"
tree=$work/engine
prefix=$work/prefix
export CC=${CC:-gcc-14} CXX=${CXX:-g++-14}
python3 "$root/integrations/radiance/prepare.py" "$repo" "$tree"
patches=(deferred.patch)
if [ "$arm" = D ]; then patches+=(specialize.patch); fi
for file in "${patches[@]}"; do
    GIT_CEILING_DIRECTORIES="$work" git -C "$tree" apply --no-index --whitespace=error-all "$here/$file"
done
cmake -S "$tree" -B "$tree/build" -G Ninja -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_HIP_COMPILER=/opt/rocm/llvm/bin/clang++ -DCMAKE_HIP_COMPILER_ROCM_ROOT=/opt/rocm \
    -DRAD_GPU_TARGETS=gfx1201 -DRAD_WITH_HIP=ON -DRAD_BUILD_TESTS=OFF -DRAD_SEALKV_NATIVE=ON
cmake --build "$tree/build" --parallel "${JOBS:-12}" --target radiance rad-convert \
    libr4d libgeneric libref libavx libquant qwen4exp_fp8 sealkv
python3 "$root/runtime/link.py" "$tree/build" "$prefix/bin"
bash "$root/runtime/install.sh" "$tree" "$prefix"
if [ "$arm" = D ]; then
    "$CXX" -std=c++20 -I"$tree/core" -I"$tree/abi" -I"$tree/libquant" \
        -I"$tree/build/rad_include" -I"$tree/vendor/cpp-httplib" \
        "$here/slot.cpp" -o "$work/check-slot"
    "$work/check-slot"
fi
