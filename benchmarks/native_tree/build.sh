#!/usr/bin/env bash
# Build an isolated, Qwen4 B1 page tree engine. Do not install over a normal release.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
root=$(realpath "$here/../..")
arm=${1:?choose tree or precise}
repo=$(realpath "${2:?pass a checkout with the pinned Radiance commit}")
work=$(realpath -m "${3:?pass a new temporary directory}")
case $arm in tree|precise) ;; *) echo "choose tree or precise" >&2; exit 2 ;; esac
mkdir "$work"
tree=$work/engine
prefix=$work/prefix
export CC=${CC:-gcc-14} CXX=${CXX:-g++-14}
python3 "$root/integrations/radiance/prepare.py" "$repo" "$tree"
patches=(tree.patch)
if [ "$arm" = precise ]; then patches+=(precision.patch); fi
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
bash "$here/check.sh" "$tree" "$work/check-slot"
