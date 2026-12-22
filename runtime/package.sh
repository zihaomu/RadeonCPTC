#!/usr/bin/env bash
# Only ship the installation tree, never the build or model directories.
set -euo pipefail
prefix=$(realpath "${1:?installation prefix}")
out=$(realpath -m "${2:?archive path outside the prefix}")
if [[ $out == "$prefix"/* || -e $out || -e $out.sha256 ]]; then
    echo "Choose a new archive path outside the installation" >&2
    exit 1
fi
"$prefix/bin/radeoncptc" doctor --cpu
mkdir -p "$(dirname "$out")"
tar -C "$prefix" --sort=name --mtime=@0 --owner=0 --group=0 --numeric-owner \
    --exclude='__pycache__' --exclude='*.pyc' --exclude='*.rad' --exclude='*.safetensors' \
    -cf - bin include lib share | gzip -1n >"$out"
(cd "$(dirname "$out")" && sha256sum "$(basename "$out")" >"$(basename "$out").sha256")
