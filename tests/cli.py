"""Exercise an actual encoding and check truncation, corruption and overwrite refusal."""
from array import array
import json
from pathlib import Path
import random
import subprocess
import sys
import tempfile

exe = str(Path(sys.argv[1]).resolve())
with tempfile.TemporaryDirectory() as tmp:
    def run(*args, valid=True):
        p = subprocess.run([exe, *args], cwd=tmp, text=True, capture_output=True)
        if (p.returncode == 0) != valid:
            raise AssertionError((args, p.returncode, p.stderr))
        return p.stdout
    root = Path(tmp)
    rng = random.Random(20261222)
    x = array('f', [rng.gauss(0, 1) for _ in range(128 * 128)])
    x[:128] = array('f', [0] * 128)
    (root / 'x').write_bytes(x.tobytes())
    run('encode', '128', '128', '4', 'x', 'q')
    assert json.loads(run('inspect', 'q')) == dict(n=128, k=128, bits=4, code_bytes=8192)
    run('decode', 'q', 'y')
    y = array('f', (root / 'y').read_bytes())
    assert len(y) == len(x) and not any(y[:128])
    nmse = sum((a-b)**2 for a,b in zip(x,y)) / sum(v*v for v in x)
    print(f"Gaussian test NMSE = {nmse:.6f}")
    assert nmse < .02
    run('decode', 'q', 'y', valid=False)
    buf = (root / 'q').read_bytes()
    for data in (b'', buf[:-1], buf+b'x', buf[:400]+bytes([buf[400]^1])+buf[401:]):
        (root / 'bad').write_bytes(data)
        run('inspect', 'bad', valid=False)
