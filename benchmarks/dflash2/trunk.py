"""Compare A and B at the level of Qwen4 RAD tensor names, encodings, shapes and payloads."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "runtime"), str(ROOT / "integrations/radiance")]
from checkpoint import HEADER, ENTRY, PAIR, directory, read, require, string


def tensors(stream):
    h = HEADER.unpack(read(stream, 0, HEADER.size))
    names = read(stream, h[8], h[9])
    index = read(stream, h[12], ENTRY.size * h[13])
    planes = read(stream, h[14], PAIR.size * h[15])
    descriptors = read(stream, h[16], 568 * h[17])
    result = {}
    for e in ENTRY.iter_unpack(index):
        parts = [PAIR.unpack_from(planes, PAIR.size * j) for j in range(e[15], e[15] + e[14])]
        result[string(names, e[0])] = (descriptors[e[3]*568:(e[3]+1)*568], e[4:5+e[4]], parts)
    return result


def compare(a, b):
    for path in (a, b):
        info = directory(path, deep=True, full=True)
        require(info["schemes"].get("cptc16q5") == 10230, "expected full CPTC4 Down")
    digest = hashlib.sha256()
    count = 0
    with a.open("rb") as f, b.open("rb") as g:
        left, right = tensors(f), tensors(g)
        trunk = {k for k in left if not k.startswith(("blk.40.", "mtp."))}
        require(len(trunk) == 21608 and left.keys() & right.keys() == trunk, "changed trunk")
        require(len(left) - len(trunk) == 541 and len(right) - len(trunk) == 77 and
                all(k.startswith("dflash.") for k in right.keys() - trunk), "unexpected draft")
        for k, (encoding, shape, parts) in left.items():
            if k not in trunk:
                continue
            descriptor, dims, other = right[k]
            require((encoding, shape, len(parts)) == (descriptor, dims, len(other)), k)
            digest.update(k.encode())
            digest.update(encoding)
            for (o, length), (p, size) in zip(parts, other):
                require(length == size, k)
                for start in range(0, size, 4 << 20):
                    chunk = min(4 << 20, size - start)
                    data = read(f, o + start, chunk)
                    require(data == read(g, p + start, chunk), f"{k} byte {start}")
                    digest.update(data)
                    count += chunk
    return dict(trunk_count=len(trunk), bytes_checked=count, logical_digest=digest.hexdigest(),
                added=len(right) - len(trunk), removed=len(left) - len(trunk))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mtp", type=Path)
    parser.add_argument("dflash2", type=Path)
    args = parser.parse_args()
    print(json.dumps(compare(args.mtp, args.dflash2), indent=2))
