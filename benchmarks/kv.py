"""Offline CPTC16 sensitivity on fixed Qwen4 BF16 QSA pages.

One 128-token cold slice is compressed. All other selected tokens stay BF16.
Weights use the public CPU codec with the channel axis as the cyclic ring.
No online search latency or KV capacity claim can be inferred from this test.
"""
import argparse
import json
from pathlib import Path
import subprocess
import tempfile
import time

import numpy as np


def trace(path):
    with path.open("rb") as f:
        magic,rank,layer,n,t,used,ng = map(int,np.fromfile(f,"<i4",7))
        if magic!=0x314c5351 or not 128<=used<=2051 or not 1<=ng<=513:
            raise ValueError("bad QSL1 capture")
        pages = np.fromfile(f,"<i4",(used+3)//4)
        groups = np.fromfile(f,"<i4",ng)
        def bf16(shape):
            return (np.fromfile(f,"<u2",np.prod(shape)).astype("u4")<<16).view("f4").reshape(shape)
        q = bf16((8,256))
        x = bf16((ng*16,2,256))
    pos = (pages[:,None]*4+np.arange(4)).ravel()[:used]
    if not np.array_equal(np.unique(pages//4),groups) or pos.min()<0 or pos.max()>=n:
        raise ValueError("invalid QSA page selection")
    index = np.searchsorted(groups,pos//16)*16+pos%16
    return q,x[index[pos.argsort()]],dict(rank=rank,layer=layer,context=n,selected=used)


def encode(binary,x,bits):
    with tempfile.TemporaryDirectory() as folder:
        src,packed,dst = [Path(folder)/s for s in ("in","codes","out")]
        x.T.copy().tofile(src)
        start = time.perf_counter()
        subprocess.run([binary,"encode","256","128",str(bits),src,packed],check=True,
                       stdout=subprocess.DEVNULL)
        elapsed = time.perf_counter()-start
        subprocess.run([binary,"decode",packed,dst],check=True,stdout=subprocess.DEVNULL)
        return np.fromfile(dst,"<f4").reshape(256,128).T,packed.stat().st_size,elapsed


def attention(q,x):
    z = q.astype("f8")@x[:,0].T/16
    a = np.exp(z-z.max(1,keepdims=True))
    p = a/a.sum(1,keepdims=True)
    return p,p@x[:,1]


def evaluate(path,binary):
    q,x,meta = trace(path)
    p,y = attention(q,x)
    k,kb,kt = encode(binary,x[:128,0],4)
    for bits in (4,2):
        v,vb,vt = encode(binary,x[:128,1],bits)
        for key,value in ((True,False),(False,True),(True,True)):
            if not value and bits==2:
                continue
            a = x.copy()
            if key:
                a[:128,0] = k
            if value:
                a[:128,1] = v
            r,out = attention(q,a)
            print(json.dumps(dict(**meta,k=4 if key else 16,v=bits if value else 16,
                  key_seconds=kt if key else 0,value_seconds=vt if value else 0,
                  slice_bytes=(kb if key else 65536)+(vb if value else 65536),
                  mass=float(p[:,:128].sum(1).mean()),
                  kl=float((p*(np.log(p.clip(1e-300))-np.log(r.clip(1e-300)))).sum(1).mean()),
                  relative_l2=float(np.linalg.norm(out-y)/np.linalg.norm(y)))),flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary",type=Path)
    parser.add_argument("traces",nargs="+",type=Path)
    args = parser.parse_args()
    for path in args.traces:
        evaluate(path,args.binary.resolve())
