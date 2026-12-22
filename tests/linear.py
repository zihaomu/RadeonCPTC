"""Cross-check the HIP linear executable against quantized NumPy products."""
from pathlib import Path
import subprocess
import sys
import tempfile
import numpy as np

binary = Path(sys.argv[1]).resolve()
rng = np.random.default_rng(113)
with tempfile.TemporaryDirectory() as d:
    tmp = Path(d)
    for index, path in enumerate(sys.argv[2:]):
        if index == 0:
            print("Checking both dot4 and WMMA on fractional activation scales")
        subprocess.run([binary/"rcptc", "decode", path, tmp/"w.f32"], check=True)
        w = np.fromfile(tmp/"w.f32", dtype="<f4").reshape(2048,256)
        (tmp/"w.f32").unlink()
        for size in (1, 2, 17, 33, 257):
            x = rng.normal(size=(size,256)).astype("<f4")
            if size > 2:
                x[-1] = 0
            x.tofile(tmp/"x.f32")
            subprocess.run([binary/"rcptc-linear", path, tmp/"x.f32", tmp/"y.bf16",
                            "--fwht128"], check=True)
            y = (np.fromfile(tmp/"y.bf16", dtype="<u2").astype("<u4") << 16).view("<f4")
            (tmp/"y.bf16").unlink()
            for j in range(7):
                a = x.reshape(-1,2,1<<j)
                lo = a[:,0].copy()
                a[:,0] += a[:,1]
                a[:,1] = lo - a[:,1]
            blocks = x.reshape(-1,128)
            sf = np.max(np.abs(blocks), axis=1, keepdims=True) / 127
            quant = np.rint(blocks / np.where(sf == 0, 1, sf)).clip(-127,127)
            ref = (quant * sf).reshape(size,256).astype("f8") @ w.astype("f8").T
            err = np.linalg.norm(ref.ravel()-y) / np.linalg.norm(ref)
            print(f"expert={index} M={size} relative_l2={err:.7f}")
            if not err < .004 or (size > 2 and np.any(y[-2048:])):
                raise ValueError("W4A8 mismatch")
