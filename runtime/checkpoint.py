"""Bounded reader for the Qwen4 RAD v2 weight directory, independent of ROCm."""
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import re
import struct

from export_expert import ENTRY, HEADER, TABLE

# Native journaling uses a strict comparison on the uncompressed F32
# byte count. Even the 2048 x 512 Down matrices must enter this queue.
JOURNAL_THRESHOLD = 2 * 1024**2

PAIR = struct.Struct("<QQ")
TAG = struct.pack("<II", 0x43505443, 0x9282a981)
DOWN = re.compile(r"blk\.(\d+)\.ffn_down_exps\.(\d+)\.weight")
SUPPORTED = {"plain", "affine", "trellis", "cptc16q5"}


def require(ok, why):
    if not ok:
        raise ValueError(why)


def sha256(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def read(f, pos, size):
    require(0 <= size <= 128*1024**2, "metadata too large")
    f.seek(pos)
    buf = f.read(size)
    require(len(buf) == size, "short read")
    return buf


def string(buf, offset):
    end = buf.find(b"\0", offset, offset+4096)
    require(end > offset, "invalid tensor name")
    return buf[offset:end].decode("utf-8")


def directory(path, deep=False, full=True):
    path = Path(path)
    with path.open("rb") as f:
        size = path.stat().st_size
        h = HEADER.unpack(read(f, 0, HEADER.size))
        require(h[:3] == (0x31444152, 2, size), "expected complete RAD v2 checkpoint")
        require(not any(h[24:]) and h[22]+h[23] == size, "unsupported header or payload")
        end = HEADER.size
        for i, stride in zip(range(8,24,2), (1,24,ENTRY.size,16,568,1,1,1)):
            require(end <= h[i] <= size and h[i+1]*stride <= size-h[i],
                    f"invalid section {i}")
            end = h[i]+h[i+1]*stride
        names = read(f, h[8], h[9])
        entries = read(f, h[12], ENTRY.size*h[13])
        planes = read(f, h[14], 16*h[15])
        enc = read(f, h[16], 568*h[17])
        schemes = [string(enc, i*568) for i in range(h[17])]
        require(set(schemes) <= SUPPORTED, "unsupported encoding")
        previous, plane, counts, blocks = h[22], 0, Counter(), Counter()
        seen = set()
        for e in ENTRY.iter_unpack(entries):
            name = string(names, e[0])
            require(name not in seen and e[3] < len(schemes), "duplicate name or bad encoding")
            seen.add(name)
            require(1 <= e[4] <= 6 and min(e[5:5+e[4]]) > 0, "invalid shape")
            require(e[15] == plane and 1 <= e[14] <= 8 and plane+e[14] <= h[15],
                    "invalid plane index")
            require(previous <= e[16] and e[16]+e[17] <= size, "overlapping tensor")
            previous = e[16]
            spans = []
            for j in range(plane, plane+e[14]):
                start, nbytes = PAIR.unpack_from(planes, 16*j)
                require(previous <= start and nbytes and start+nbytes <= e[16]+e[17],
                        "invalid plane range")
                spans.append((start,nbytes))
                previous = start+nbytes
            previous = e[16]+e[17]
            plane += e[14]
            scheme = schemes[e[3]]
            counts[scheme] += 1
            match = DOWN.fullmatch(name)
            if match:
                layer, expert = map(int,match.groups())
                require(layer <= 40 and expert < 256 and name ==
                        f"blk.{layer}.ffn_down_exps.{expert}.weight", "invalid expert")
                blocks[layer] += 1
            if scheme != "cptc16q5":
                continue
            require(match and layer < 40 and e[4:7] == (2,2048,512),
                    "unsupported CPTC projection")
            require([n for _,n in spans] == [524288,8192,63,8,16], "bad CPTC planes")
            if deep:
                require(read(f,*spans[2]) == TABLE and read(f,*spans[3]) == TAG,
                        "bad codebook or marker")
                require(all(math.isfinite(v) and v >= 0 for v, in
                            struct.iter_unpack("<f", read(f,*spans[1]))), "invalid row scale")
                require(all(math.isfinite(v) for v in struct.unpack("<4f", read(f,*spans[4]))),
                        "invalid column scale")
        require(plane == h[15], "unreferenced plane records")
        if full:
            require(all(blocks[layer] == 256 for layer in range(40)), "missing Qwen4 expert")
            require(counts["cptc16q5"] in (0,10230), "partial CPTC checkpoint")
        return dict(format="RAD v2", bytes=size, tensors=h[13], planes=h[15],
                    schemes=dict(counts), down_per_layer=dict(sorted(blocks.items())),
                    checked_cptc_tables=bool(deep and counts["cptc16q5"]))


def source(path):
    root = Path(path).resolve()
    index = root/"model.safetensors.index.json"
    names = json.loads(index.read_bytes())["weight_map"]
    headers = {}
    dtypes = Counter()
    for name, shard in names.items():
        file = (root/shard).resolve()
        require(file.parent == root, "shard outside checkpoint")
        if shard not in headers:
            with file.open("rb") as f:
                length, = struct.unpack("<Q", read(f,0,8))
                headers[shard] = (json.loads(read(f,8,length)),file.stat().st_size-length-8)
        header, size = headers[shard]
        item = header[name]
        start,end = item["data_offsets"]
        require(0 <= start < end <= size, "invalid safetensors span")
        if item["dtype"] == "BF16":
            require(math.prod(item["shape"])*2 == end-start, "bad BF16 extent")
        dtypes[item["dtype"]] += 1
    for layer in range(40):
        for proj, shape in (("down_proj",[256,2048,512]), ("gate_up_proj",[256,1024,2048])):
            name = f"model.language_model.layers.{layer}.mlp.experts.{proj}"
            item = headers[names[name]][0][name]
            require(item["dtype"] == "BF16" and item["shape"] == shape, "unexpected expert bank")
    return dict(tensors=len(names), shards=len(headers), dtypes=dict(dtypes),
                index_sha256=sha256(index))


def grams(root):
    root = Path(root)
    info = json.loads((root/"complete.json").read_bytes())
    require(info["layers"] == 41 and info["tokens"] > 0, "incomplete calibration")
    for i in range(41):
        for projection, width in (("down",512),("gate_up",2048)):
            path = root/f"gram.r0.blk.{i}.ffn_{projection}_exps.bin"
            with path.open("rb") as f:
                tag, k, count, flags = struct.unpack("<8sQQQ",read(f,0,32))
            require(tag == b"RADGRAM2" and k == width and count > 0 and flags == 0
                    and path.stat().st_size == 32+4*k*k, "bad calibration " + path.name)
    return info


def pin_inputs(src, calibration, recipe, converter, output, resume):
    """Never mix GPTQ sidecars from two nearly identical Gram collections."""
    path = output.with_name(output.name+".inputs.json")
    if resume and not path.is_file():
        raise ValueError("missing input manifest for resume")
    if not resume and path.exists():
        raise FileExistsError(path)
    index = src/"model.safetensors.index.json"
    shards = sorted(set(json.loads(index.read_bytes())["weight_map"].values()))
    # The converter also journals its layout. Record the byte contents of
    # calibration and checkpoint files, not only filenames or timestamps.
    inputs = {"large_f32_bytes":JOURNAL_THRESHOLD,"converter":sha256(converter),
              "source":{name:sha256(src/name) for name in shards+[index.name]},
              "calibration":{p.name:sha256(p) for p in sorted(calibration.glob("gram.*.bin"))},
              "recipe":{name:sha256(recipe/name) for name in ("qwen4.recipe","cptc.lut")}}
    if resume:
        require(json.loads(path.read_bytes())==inputs,"conversion inputs changed since first write")
    else:
        with path.open("x") as f:
            json.dump(inputs,f,indent=2,sort_keys=True)
            f.write("\n")
