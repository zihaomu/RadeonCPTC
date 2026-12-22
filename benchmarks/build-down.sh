#!/usr/bin/env bash
set -euo pipefail
host=${1:?pass the native host export}
lib=${2:-build-hip}
"${CXX:-g++}" -std=c++17 -O3 -Iinclude -I"$host/abi" -I"$host/build/rad_include" \
  -I"$host/libr4d" -I"$host/kernelcommon" -I"$host/libquant" -D__HIP_PLATFORM_AMD__ \
  -I/opt/rocm/include benchmarks/down.cpp -L/opt/rocm/lib -L"$lib" -Wl,-rpath,'$ORIGIN:/opt/rocm/lib' \
  -lamdhip64 -lrcptc_hip -ldl -o "$lib/down"
