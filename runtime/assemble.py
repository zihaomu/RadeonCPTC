"""Reproduce the pinned Down-only research checkpoint from calibrated sidecars.

Only accepts one SHA-256 pinned IQR source and publishes one known output
digest. This is an offline cache import. For other inputs use quantize.
"""
import hashlib
import json
import os
from pathlib import Path
import struct
import tempfile

from checkpoint import DOWN, ENTRY, HEADER, PAIR, TABLE, TAG, directory, read, require, sha256, string

PARENT = "d8cf7e224461c9fca8ec0bb732eef5b2ecfcd43029670290712ce89ff39e57e0"
EXPECTED = "9fc70c50ac001b67e9a0ca769325d5399438123b030e562deaae46c14380700d"
SIZES = (524288,8192,63,8,16)


def align(x,n):
    return ((x+n-1)//n)*n


def metadata(src):
    h = list(HEADER.unpack(read(src,0,HEADER.size)))
    names = bytearray(read(src,h[8],h[9]))
    meta = read(src,h[10],h[12]-h[10])
    entries = read(src,h[12],h[13]*ENTRY.size)
    planes = read(src,h[14],h[15]*16)
    enc = bytearray(read(src,h[16],h[17]*568))
    vocab = bytearray(read(src,h[18],h[19]))

    def intern(text):
        pos = len(names)
        names.extend(text.encode()+b"\0")
        return pos

    opt = intern("block=1x*,codes=u4,damp=0.01,scale=f32,tcq=16,tcq_code=cptc16q5,"
                 "tcq_gain=1.12,tcq_order=1,tcq_rows=128,transform=fwht128")
    recipe = names[h[6]:names.index(0,h[6])].decode()
    h[6] = intern("# Research export. See accompanying manifest for target overrides.\n"+recipe)
    h[7] = intern("Radiance CPTC16Q5 experiment B down layer_limit=40, parent sha256="+PARENT)
    descriptor = enc[8*568:9*568]
    struct.pack_into("24s",descriptor,0,b"cptc16q5")
    struct.pack_into("<q",descriptor,56+64*2+48,63)
    struct.pack_into("24s",descriptor,56+64*3,b"trellis.cptc")
    enc.extend(descriptor)
    tensors = []
    count = 0
    for row in ENTRY.iter_unpack(entries):
        e = list(row)
        name = string(names,e[0])
        match = DOWN.fullmatch(name)
        use = bool(match and int(match.group(1))<40 and string(names,e[1])=="gptq")
        old = [PAIR.unpack_from(planes,16*(e[15]+j)) for j in range(e[14])]
        if use:
            e[2],e[3] = opt,h[17]
        sizes = SIZES if use else [length for _,length in old]
        e[14],e[15] = len(sizes),count
        count += len(sizes)
        tensors.append((name,e,old,use,sizes))
    h[9] = len(names)
    h[10] = align(h[8]+h[9],8)
    h[12] = align(h[10]+len(meta),8)
    h[14] = align(h[12]+len(entries),8)
    h[15] = count
    h[16] = align(h[14]+count*16,8)
    h[17] += 1
    base = h[18]
    h[18] = align(h[16]+len(enc),8)
    for i in range(16,56,8):
        address, = struct.unpack_from("<Q",vocab,i)
        if address:
            struct.pack_into("<Q",vocab,i,h[18]+address-base)
    h[20] = align(h[18]+len(vocab),8)
    cursor = h[22] = align(h[20],2**21)
    index,layout = bytearray(),bytearray()
    for _,e,_,_,sizes in tensors:
        cursor = e[16] = align(cursor,4096)
        for size in sizes:
            cursor = align(cursor,256)
            layout.extend(PAIR.pack(cursor,size))
            cursor += size
        e[17] = cursor-e[16]
        index.extend(ENTRY.pack(*e))
    h[2] = align(cursor,4096)
    h[23] = h[2]-h[22]
    sections = [(0,HEADER.pack(*h)),(h[8],names),(h[10],meta),(h[12],index),
                (h[14],layout),(h[16],enc),(h[18],vocab)]
    return h[2], sections, tensors


def assemble(source, cache, output):
    require(not output.exists(), "output exists")
    require(sha256(source) == PARENT, "source digest mismatch")
    with source.open("rb") as src, tempfile.NamedTemporaryFile(dir=output.parent) as dst:
        size, sections, tensors = metadata(src)
        dst.truncate(size)
        for pos,buf in sections:
            dst.seek(pos)
            dst.write(buf)
        for name,e,old,use,sizes in tensors:
            cursor = e[16]
            if use:
                raw = (cache/name).read_bytes()
                info = json.loads((cache/(name+".json")).read_bytes())
                require(len(raw)==532496 and info["key"]==name and
                        hashlib.sha256(raw).hexdigest()==info["sha256"], "bad sidecar "+name)
                data = (raw[:524288],raw[524288:-16],TABLE,TAG,raw[-16:])
            for j,length in enumerate(sizes):
                cursor = align(cursor,256)
                dst.seek(cursor)
                if use:
                    dst.write(data[j])
                else:
                    for off in range(0,length,16<<20):
                        dst.write(read(src,old[j][0]+off,min(length-off,16<<20)))
                cursor += length
        dst.flush()
        os.fsync(dst.fileno())
        path = Path(dst.name)
        result = directory(path,deep=True)
        require(sha256(path)==EXPECTED,"assembled file digest mismatch")
        os.link(path,output)
    return dict(result,sha256=EXPECTED)
