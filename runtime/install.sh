#!/usr/bin/env bash
# Install the userspace files alongside the linked engine and converter.
set -euo pipefail
root=$(cd "$(dirname "$0")"/.. && pwd)
tree=$(realpath "${1:?pinned build tree}")
prefix=$(realpath -m "${2:?install prefix}")
share="$prefix/share/radeoncptc"
mkdir -p "$prefix/bin" "$share"/{architectures,kernels,quantizers,licenses}
${CXX:-g++-14} -std=c++17 -D__HIP_PLATFORM_AMD__ -I/opt/rocm/include "$root/runtime/doctor.cpp" \
    -L/opt/rocm/lib -Wl,-rpath,/opt/rocm/lib -lamdhip64 -o "$prefix/bin/rc-doctor"
install -m 755 "$root/runtime/radeoncptc" "$prefix/bin/"
install -m 644 "$root/runtime/VERSION" "$root/runtime/assemble.py" "$root/runtime/checkpoint.py" "$root/integrations/radiance/export_expert.py" \
    "$root/python/radeoncptc.py" "$share/"
install -m 644 "$tree/scripts/experiments/qwen4_35b_calibrate.py" "$share/calibrate.py"
stage=$(mktemp -d)
trap 'rm -rf -- "$stage"' EXIT
python3 "$root/integrations/radiance/recipe.py" "$tree" "$stage/quant"
mkdir -p "$share/quant"
install -m 644 "$stage/quant/"* "$share/quant/"
for f in LICENSE NOTICE; do
    cp "$root/$f" "$share/licenses/$f"
    cp "$tree/$f" "$share/licenses/Radiance-$f"
done
cp "$root/THIRD_PARTY.md" "$tree/vendor/UPSTREAM" "$share/licenses/"
for lib in cpp-httplib llama rapidyaml yyjson; do
    cp "$tree/vendor/$lib"/LICENSE* "$share/licenses/$lib-LICENSE"
done
python3 - "$root" "$share/build.json" <<'PY'
import hashlib,json,sys,subprocess
from pathlib import Path
root = Path(sys.argv[1])
sys.path.insert(0,str(root/"integrations/radiance"))
from prepare import PIN
path=Path(sys.argv[2])
rev=subprocess.run(["git","-C",root,"rev-parse","HEAD"],text=True,capture_output=True)
hashes={}
for name in ("rc-engine","rc-convert","rc-doctor","radeoncptc"):
    with (path.parents[2]/"bin"/name).open("rb") as f:
        hashes[name]=hashlib.file_digest(f,"sha256").hexdigest()
path.write_text(json.dumps(dict(revision=rev.stdout.strip() or "source archive",
                upstream=PIN,sha256=hashes),indent=2)+"\n")
PY
