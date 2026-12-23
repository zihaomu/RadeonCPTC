#!/usr/bin/env bash
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
tree=$1
dest=$2
"${CXX:-g++}" -std=c++20 -O2 -fsanitize=undefined -fno-sanitize-recover=all \
    -I"$tree/core" -I"$tree/abi" -I"$tree/libquant" \
    -I"$tree/build/rad_include" -I"$tree/vendor/cpp-httplib" \
    "$here/state.cpp" -o "$dest"
"$dest"
