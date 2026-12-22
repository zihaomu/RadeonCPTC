"""Compare both TP layouts against dense FP32 reconstruction on gfx1201."""
from pathlib import Path
import struct
import subprocess
import sys
import tempfile

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"python"))
from radeoncptc import MoE

binary = Path(sys.argv[1]).resolve()
torch.manual_seed(79)


def matrix(path, n, k):
    shape = struct.pack("<3I", n, k, 4)
    rows = torch.rand(n)*0.0001
    groups = 0.5+torch.rand(k//128)
    payload = rows.numpy().tobytes()+groups.numpy().tobytes()
    payload += torch.randint(256, (n*k//2,), dtype=torch.uint8).numpy().tobytes()
    checksum = 2166136261
    for byte in shape+payload:
        checksum = ((checksum ^ byte)*16777619) & 0xffffffff
    path.write_bytes(b"RCPTC\0\0\0"+struct.pack("<I",1)+shape+struct.pack("<II",checksum,0)+payload)
    tmp = path.with_suffix(".f32")
    subprocess.run([binary/"rcptc", "decode", path, tmp], check=True)
    return torch.from_file(str(tmp),size=n*k).view(n,k).cuda()


def check(actual, ref, limit):
    err = float((actual.float()-ref).norm()/ref.norm().clamp_min(1e-9))
    if not err < limit:
        raise AssertionError((err,limit))
    return round(err,6)


def fwht(x):
    for h in [1,2,4,8,16,32,64]:
        a,b = x.reshape(-1,2,h).unbind(1)
        x = torch.stack([a+b,a-b],1).view_as(x)
    return x


def unpack(a, s):
    return a.float()*s.repeat_interleave(128,dim=1)


def test(folder, tp):
    k = 512//tp
    paths = [folder/f"{tp}-{i}" for i in range(4)]
    gu_ref = torch.stack([matrix(p,2*k,2048) for p in paths[:2]])
    dn_ref = torch.stack([matrix(p,2048,k) for p in paths[2:]])
    with MoE(paths[:2]*5, paths[2:]*5, tp, library=binary/"librcptc_hip.so") as moe:
        for t in (1,2,17,129):
            x = torch.randn(t,2048,device="cuda",dtype=torch.bfloat16)
            z = torch.randn(t,10,device="cuda")
            z[0]=0
            if t>1:
                x[1]=0
            out, trace = moe(x,z,trace=True)
            ids, off, order, coeff, a, s, gu, aq, sq, down = trace
            assert ids[0].tolist()==list(range(8)) and off[-1]==8*t
            check(unpack(a,s),fwht(x.float()),0.01)
            expert = ids.flatten()[order]%2

            def linear(v,w):
                return torch.where(expert[:,None].bool(),v@w[1].T,v@w[0].T)

            g = check(gu,linear(unpack(a,s)[order//8],gu_ref),0.003)
            gate,up = gu.float().chunk(2,1)
            q = check(unpack(aq,sq),fwht(torch.nn.functional.silu(gate)*up),0.012)
            ref = linear(unpack(aq,sq),dn_ref)
            d = check(down,ref,0.004)
            ref = (ref[order.argsort()].reshape(t,8,2048)*coeff[:,:,None]).sum(1)
            print(tp,t,g,q,d,check(out,ref,0.005),flush=True)


with tempfile.TemporaryDirectory() as tmp:
    for ranks in (1,2):
        test(Path(tmp),ranks)
