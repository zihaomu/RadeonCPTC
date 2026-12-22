"""Create a disposable copy of a verified checkpoint with unfinished journal entries."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import shutil

from checkpoint_diff import ENTRY, HEADER, PAIR, directory, read, require, string
from checkpoint import sha256


def prefix(journal, filename, count):
    lines = journal.splitlines(keepends=True)
    require(0 < count < len(lines)-1, "invalid tail length")
    fields = lines[0].split(maxsplit=3)
    require(len(fields) == 4 and fields[:2] == ["RADJOURNAL","1"]
            and Path(fields[-1].strip()).name == filename, "unexpected journal")
    names = []
    for line in lines[1:]:
        words = line.split()
        require(len(words) == 2 and words[0] == "DONE" and line.endswith("\n"),
                "incomplete journal entry")
        names.append(words[1])
    require(len(names) == len(set(names)), "duplicate completed weight")
    return "".join(lines[:-count]), set(names), set(names[-count:])


def prepare(src, journal, dest, count, expect):
    info = directory(src, deep=True)
    manifest = src.with_name(src.name+".inputs.json")
    require(manifest.is_file(), "missing input manifest")
    kept, names, lost = prefix(journal.read_text(), src.name, count)
    require(sha256(src) == expect, "source digest mismatch")
    parts = []
    schemes = Counter()
    with src.open("rb") as f:
        header = HEADER.unpack(read(f, 0, HEADER.size))
        strings = read(f, header[8], header[9])
        entries = read(f, header[12], ENTRY.size*header[13])
        planes = read(f, header[14], PAIR.size*header[15])
        descriptors = read(f, header[16], 568*header[17])
        for row in ENTRY.iter_unpack(entries):
            name = string(strings, row[0])
            names.discard(name)
            if name in lost:
                scheme = string(descriptors[568*row[3]:568*(row[3]+1)], 0)
                schemes[scheme] += 1
                for j in range(row[15],row[15]+row[14]):
                    parts.append(PAIR.unpack_from(planes, PAIR.size*j))
    require(not names and sum(schemes.values()) == count, "wrong model or journal")
    # Never reopen the original for writing, overwrite a destination or share an inode.
    dest.mkdir()
    block = bytes(1024**2)
    with src.open("rb") as source, (dest/src.name).open("xb") as copy:
        shutil.copyfileobj(source, copy, len(block))
        require(copy.tell() == info["bytes"], "copy length mismatch")
        for offset, size in parts:
            copy.seek(offset)
            while size:
                n = min(size, len(block))
                copy.write(block[:n])
                size -= n
    with (dest/manifest.name).open("xb") as f:
        f.write(manifest.read_bytes())
    with (dest/(src.name+".journal")).open("x") as f:
        f.write(kept)
    return dict(source_sha256=expect, kept=len(kept.splitlines())-1, removed=count,
                prefix_sha256=hashlib.sha256(kept.encode()).hexdigest(),
                zeroed_planes=len(parts), zeroed_bytes=sum(size for _,size in parts),
                removed_by_scheme=dict(schemes))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("src","journal","dest"):
        p.add_argument(name, type=Path)
    p.add_argument("--remove", type=int, required=True)
    p.add_argument("--expect", required=True)
    args = p.parse_args()
    print(json.dumps(prepare(args.src,args.journal,args.dest,args.remove,args.expect),indent=2))
