"""Use with two different CPTC4 shard files and the matching HIP build."""
from pathlib import Path
import subprocess
import sys
import tempfile

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"python"))
from radeoncptc import RoutedDown, pack

binary = Path(sys.argv[1]).resolve()
lib = binary/"librcptc_hip.so"
weights = sys.argv[2:4]
if len(weights) != 2:
    raise ValueError("provide two expert files")
words, scales = pack(weights, lib)
assert words.shape == (2,65536) and scales.shape == (2,2050)
assert not torch.equal(words[0], words[1])
if "--host-only" in sys.argv:
    print("PASS CPU binding on two expert files")
    sys.exit(0)

torch.manual_seed(41)
refs = []
with tempfile.TemporaryDirectory() as d:
    for i, path in enumerate(weights):
        f = Path(d)/f"{i}.f32"
        subprocess.run([binary/"rcptc","decode",path,f], check=True)
        refs.append(torch.from_file(str(f),size=2048*256).reshape(2048,256).double().clone())

with RoutedDown(weights, library=lib) as down:
    for m in (8, 257):
        x = torch.randint(-127,128,(m,256),dtype=torch.int8,device="cuda")
        sf = torch.rand((m,2),dtype=torch.float32,device="cuda")
        buffers = down.allocate(m)
        offsets = torch.tensor([0,m//2,m],dtype=torch.int32,device="cuda")
        side = torch.cuda.Stream()
        side.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(side):
            for _ in range(3):
                down(x,sf,offsets,buffers)
        torch.cuda.current_stream().wait_stream(side)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            y = down(x,sf,offsets,buffers)
        for split in (m//2,0,m):
            offsets[1] = split
            graph.replay()
            q = x.cpu().double() * sf.cpu().double().repeat_interleave(128,dim=1)
            ref = torch.cat((q[:split] @ refs[0].T,q[split:] @ refs[1].T))
            err = float(torch.linalg.norm(y.cpu().double()-ref)/torch.linalg.norm(ref))
            print(f"rows={m} split={split} relative_l2={err:.7f}")
            if not err < .004:
                raise RuntimeError("unexpected error")
        graph.reset()
print("PASS ROCm PyTorch graph replay")
