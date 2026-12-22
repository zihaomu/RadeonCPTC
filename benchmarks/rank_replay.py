"""Recombine two TP2 rank shards and compare against TP1 using calibrated experts.

Requires the local pilot's CPTC4 Gate/Up and Down B.bin and B.json sidecars.
The experts can come from different layers. Synthetic router logits exercise
the operator and shard mapping without measuring model quality.
"""
import argparse
from contextlib import ExitStack
import hashlib
import json
from pathlib import Path
import struct
import sys
import tempfile

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/"python"),str(ROOT/"integrations/radiance")]
from radeoncptc import MoE
from recipe import level


def save(folder, name, n, k, codes, rows, groups):
    assert len(codes)==n*k//2 and len(rows)==4*n and len(groups)==k//32
    shape = struct.pack("<3I",n,k,4)
    payload = rows+groups+codes
    checksum = 2166136261
    for value in shape+payload:
        checksum = ((checksum ^ value)*16777619)&0xffffffff
    path = folder/(name+".rcptc")
    header = b"RCPTC\0\0\0"+struct.pack("<I",1)+shape+struct.pack("<II",checksum,0)
    path.write_bytes(header+payload)
    return path


def split(path,out,lut,gate):
    meta = json.loads((path/"B.json").read_bytes())
    raw = (path/"B.bin").read_bytes()
    n,k = meta["shape"]
    assert (n,k)==((1024,2048) if gate else (2048,512))
    assert hashlib.sha256(raw).hexdigest()==meta["file_hash"]
    parts = []
    for size in meta["plane_bytes"]:
        parts.append(raw[:size])
        raw = raw[size:]
    codes,rows,book,groups = parts
    assert not raw and book==lut
    result = [save(out,path.name,n,k,codes,rows,groups)]
    for rank in (0,1):
        if gate:
            def halves(b):
                m = len(b)//4
                return b[rank*m:(rank+1)*m]+b[(rank+2)*m:(rank+3)*m]
            result.append(save(out,path.name+str(rank),512,k,halves(codes),halves(rows),groups))
        else:
            data = b"".join(codes[i:i+128] for i in range(128*rank,len(codes),256))
            result.append(save(out,path.name+str(rank),n,256,data,rows,groups[8*rank:8*rank+8]))
    return result


def test(args,folder):
    lut = bytes(level(s)&255 for s in range(65536))
    pairs = []
    for path in sorted(args.samples.glob("blk.*.ffn_gate_up_exps.*.weight")):
        down = path.with_name(path.name.replace("_gate_up_","_down_"))
        if (down/"B.json").exists():
            pairs.append((split(path,folder,lut,True),split(down,folder,lut,False)))
    print("expert pairs",len(pairs),flush=True)
    assert 8 <= len(pairs) <= 256
    if args.export:
        return
    torch.manual_seed(98)
    with ExitStack() as stack:
        plans = []
        for i in (0,1,2):
            g,d = zip(*[(a[i],b[i]) for a,b in pairs])
            device = "cuda:1" if i==2 else "cuda:0"
            plans.append(stack.enter_context(MoE(g,d,1 if i==0 else 2,device,args.library)))
        for tokens in (1,2,4,16,64,256):
            x = torch.randn((tokens,2048),device="cuda:0",dtype=torch.bfloat16)
            scores = torch.randn((tokens,len(pairs)),device=x.device)
            result,ref = plans[0](x,scores,trace=True)
            a,left = plans[1](x,scores,trace=True)
            b,right = plans[2](x.to("cuda:1"),scores.to("cuda:1"),trace=True)
            assert torch.equal(ref[2],left[2]) and torch.equal(ref[2],right[2].to(x.device))
            gu = torch.cat([left[6].reshape(-1,2,256),right[6].to(x.device).reshape(-1,2,256)],2)
            assert torch.equal(gu.reshape_as(ref[6]),ref[6])
            for j in (7,8):
                assert torch.equal(torch.cat((left[j],right[j].to(x.device)),1),ref[j])
            delta = a+b.to(x.device)-result
            rel = float(delta.norm()/result.norm().clamp_min(1e-12))
            print(json.dumps(dict(tokens=tokens,relative_l2=rel,max_abs=float(delta.abs().max()))),
                  flush=True)
            if rel>=0.006:
                raise RuntimeError("shard reconstruction mismatch")


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("samples",type=Path)
    p.add_argument("library",type=Path)
    p.add_argument("--export",type=Path,help="write shards without using hardware")
    args = p.parse_args()
    if args.export:
        args.export.mkdir(parents=True)
        test(args,args.export)
    else:
        with tempfile.TemporaryDirectory() as tmp:
            test(args,Path(tmp))
