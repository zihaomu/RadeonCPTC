#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Build the independent Direct package from a checkout plus ROCm and Cargo.
set -euo pipefail
if [[ $# -ne 2 ]]; then
    echo "usage: $0 BUILD_DIRECTORY NEW_PREFIX" >&2
    exit 2
fi
src=$(cd "$(dirname "$0")/.." && pwd)
build=$(realpath -m "$1")
prefix=$(realpath -m "$2")
rocm=${ROCM_PATH:-/opt/rocm}
jobs=${JOBS:-6}
if [[ -e "$prefix" || -L "$prefix" ]]; then
    echo "choose a new prefix to preserve the existing installation" >&2
    exit 2
fi
cmake -G Ninja -S "$src" -B "$build/native" \
    -DCMAKE_BUILD_TYPE=Release -DCMAKE_INSTALL_LIBDIR=lib \
    -DCMAKE_PREFIX_PATH="$rocm" -DCMAKE_HIP_COMPILER="$rocm/llvm/bin/clang++" \
    -DCMAKE_HIP_COMPILER_ROCM_ROOT="$rocm" -DRCPTC_HIP=ON -DRCPTC_DIRECT=ON \
    -DRCPTC_NATIVE_ATEN=OFF -DBUILD_TESTING=OFF
cmake --build "$build/native" --parallel "$jobs"
cargo build --manifest-path "$src/rust/Cargo.toml" --release --locked \
    --target-dir "$build/cargo" -j "$jobs"
cmake --install "$build/native" --prefix "$prefix"
install -m755 "$build/cargo/release/rcptc-service" "$prefix/bin/"
mkdir -p "$prefix/share/radeoncptc"
install -m644 "$src"/{LICENSE,NOTICE,THIRD_PARTY.md,rust/Cargo.lock} "$prefix/share/radeoncptc/"
"$prefix/bin/rcptc-direct" --help
"$prefix/bin/rcptc-service" --help
for object in "$prefix"/bin/rcptc-{service,direct} "$prefix"/lib/*.so; do
    deps=$(ldd "$object")
    printf '%s\n' "$deps"
    if grep -Ei 'not found|lib(torch|python|c10|radiance)' <<<"$deps"; then
        echo "unexpected Direct dependency in $object" >&2
        exit 1
    fi
done
