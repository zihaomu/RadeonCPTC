"""Read one CPTC Down TP2 shard from a trusted Qwen4 RAD v2 file."""
import argparse
import math
from pathlib import Path
import struct

HEADER = struct.Struct("<II30Q")
ENTRY = struct.Struct("<3Q2I6q3iI3Q16x")
TABLE = struct.pack("<63b", -127,-109,-98,-90,-84,-78,-74,-69,-65,-61,-58,-55,-51,-48,
                    -45,-43,-40,-37,-34,-32,-29,-27,-24,-21,-19,-16,-14,-11,-8,-6,-3,0,
                    3,6,8,11,14,16,19,21,24,27,29,32,34,37,40,43,45,48,51,55,58,61,65,69,
                    74,78,84,90,98,109,127)


def export(path, name, rank):
    size = path.stat().st_size
    with path.open("rb") as src:
        def read(pos, count):
            if pos + count > size or count > 128*1024**2:
                raise ValueError("invalid metadata range")
            src.seek(pos)
            data = src.read(count)
            if len(data) != count:
                raise ValueError("short read")
            return data

        header = HEADER.unpack(read(0, HEADER.size))
        if header[:3] != (0x31444152, 2, size) or rank not in (0, 1):
            raise ValueError("expected RAD v2 and a TP2 rank")
        names = read(header[8], header[9])
        directory = read(header[12], ENTRY.size * header[13])
        target = name.encode() + b"\0"
        item = next((e for e in ENTRY.iter_unpack(directory) if names.startswith(target, e[0])), None)
        if item is None:
            raise ValueError("unknown tensor")
        if (item[4:7] != (2, 2048, 512) or item[14] != 5 or item[3] >= header[17]
                or item[15] + 5 > header[15] or
                read(header[16] + 568 * item[3], 9) != b"cptc16q5\0"):
            raise ValueError("expected calibrated CPTC16Q5 2048x512 weights")
        records = read(header[14] + 16 * item[15], 80)
        planes = []
        for (pos, count), expected in zip(struct.iter_unpack("<QQ", records),
                                          (524288, 8192, 63, 8, 16)):
            if count != expected:
                raise ValueError("unexpected plane size")
            planes.append(read(pos, count))
    codes, rows, table, marker, groups = planes
    if table != TABLE or marker != struct.pack("<II", 0x43505443, 0x9282A981):
        raise ValueError("unknown codebook")
    if any(not math.isfinite(v) or v < 0 for v, in struct.iter_unpack("<f", rows)):
        raise ValueError("invalid row scale")
    if not all(map(math.isfinite, struct.unpack("<4f", groups))):
        raise ValueError("invalid group scale")
    shard = b"".join(codes[i:i+128] for i in range(rank*128, len(codes), 256))
    payload = rows + groups[rank*8:rank*8+8] + shard
    shape = struct.pack("<3I", 2048, 256, 4)
    checksum = 2166136261
    for value in shape + payload:
        checksum = ((checksum ^ value) * 16777619) & 0xffffffff
    return b"RCPTC\0\0\0" + struct.pack("<I", 1) + shape + struct.pack("<II", checksum, 0) + payload


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--layer", type=int, default=0)
    parser.add_argument("--expert", type=int, default=0)
    parser.add_argument("--rank", type=int, choices=(0, 1), default=0)
    args = parser.parse_args()
    key = f"blk.{args.layer}.ffn_down_exps.{args.expert}.weight"
    data = export(args.model, key, args.rank)
    with args.output.open("xb") as out:
        out.write(data)
