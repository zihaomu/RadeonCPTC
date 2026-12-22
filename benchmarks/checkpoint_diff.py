"""Compare logical RAD v2 tensors across independently written model files."""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
import math
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/"runtime"), str(ROOT/"integrations/radiance")]
from checkpoint import HEADER, ENTRY, PAIR, directory, read, require, string


def digest_range(stream, offset, size):
    stream.seek(offset)
    h = hashlib.sha256()
    while size:
        buf = stream.read(min(size, 4 << 20))
        require(bool(buf), "short RAD payload")
        h.update(buf)
        size -= len(buf)
    return h.hexdigest()


def family(name):
    if name.startswith(("blk.40.", "mtp.")):
        return "draft"
    match = re.fullmatch(r"blk\.\d+\.ffn_(down|gate_up)_exps\.\d+\.weight", name)
    if match:
        return "routed_"+match[1]
    if "ple_ngram" in name:
        return "ngram"
    return "other"


def inventory(path, *, full=True):
    info = directory(path, deep=True, full=full)
    tensors = {}
    with path.open("rb") as f:
        header = HEADER.unpack(read(f, 0, HEADER.size))
        names = read(f, header[8], header[9])
        entries = read(f, header[12], ENTRY.size*header[13])
        planes = read(f, header[14], PAIR.size*header[15])
        descriptors = read(f, header[16], 568*header[17])
        for row in ENTRY.iter_unpack(entries):
            name = string(names, row[0])
            descriptor = descriptors[568*row[3]:568*(row[3]+1)]
            parts = []
            for j in range(row[15], row[15]+row[14]):
                pos, size = PAIR.unpack_from(planes, PAIR.size*j)
                parts.append([size, digest_range(f, pos, size)])
            tensors[name] = dict(shape=list(row[5:5+row[4]]), scheme=string(descriptor, 0),
                                 descriptor=hashlib.sha256(descriptor).hexdigest(),
                                 parts=parts, offset=row[16])
    return dict(directory=info, tensors=tensors)


def coverage(snapshot):
    groups = defaultdict(Counter)
    for name, item in snapshot["tensors"].items():
        group = groups[family(name)]
        group["tensors"] += 1
        group["elements"] += math.prod(item["shape"])
        group["payload"] += sum(part[0] for part in item["parts"])
        group["first_plane"] += item["parts"][0][0]
    size = snapshot["directory"]["bytes"]
    payload = sum(g["payload"] for g in groups.values())
    elements = sum(g["elements"] for g in groups.values())
    require(elements > 0 and size >= payload, "invalid RAD accounting")
    return dict(bytes=size, elements=elements, payload=payload,
                non_plane_bytes=size-payload, bits_per_element=size*8/elements, groups=groups)


def compare(reference, candidate):
    left, right = reference["tensors"], candidate["tensors"]
    require(left.keys()==right.keys(), "tensor names differ")
    groups = defaultdict(Counter)
    changed_planes = defaultdict(Counter)
    for name, a in left.items():
        b = right[name]
        require(a["shape"]==b["shape"], "shape mismatch for "+name)
        key = family(name)
        stats = groups[key]
        stats["total"] += 1
        stats["relocated"] += a["offset"]!=b["offset"]
        stats["scheme_changed"] += a["scheme"]!=b["scheme"]
        stats["descriptor_changed"] += a["descriptor"]!=b["descriptor"]
        stats["payload_identical"] += a["parts"]==b["parts"]
        if a["scheme"]==b["scheme"] and len(a["parts"])==len(b["parts"]):
            for i, (old, new) in enumerate(zip(a["parts"],b["parts"])):
                if old != new:
                    changed_planes[key+"/"+a["scheme"]][str(i)] += 1
        else:
            stats["different_layout"] += 1
    return dict(reference=coverage(reference),candidate=coverage(candidate),
                comparison=groups,changed_planes=changed_planes)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model",type=Path)
    parser.add_argument("--save",type=Path,help="new private file for per-plane hashes")
    parser.add_argument("--reference",type=Path,help="reference inventory created by --save")
    args = parser.parse_args()
    current = inventory(args.model)
    if args.save:
        with args.save.open("x") as output:
            json.dump(current,output,separators=(",",":"))
    result = compare(json.loads(args.reference.read_bytes()),current) if args.reference else coverage(current)
    print(json.dumps(result,indent=2,allow_nan=False))
