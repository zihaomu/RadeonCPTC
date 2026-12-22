"""Check host recipe precedence and rank extraction with a tiny RAD fixture."""
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "integrations/radiance"))
import export_expert as expert
import recipe

CLI = sys.argv.pop()
NAME = "blk.0.ffn_down_exps.0.weight"


def fixture(path):
    names = NAME.encode() + b"\0"
    h = [0] * 32
    h[0:2] = (0x31444152, 2)
    h[8:10] = (expert.HEADER.size, len(names))
    h[12:14] = (h[8] + h[9], 1)
    h[14:16] = (h[12] + expert.ENTRY.size, 5)
    h[16:18] = (h[14] + 80, 1)
    row = [0] * 18
    row[4:7] = (2, 2048, 512)
    row[14] = 5
    data = [bytes(range(256))*2048, struct.pack("<f", 1.0)*2048,
            expert.TABLE, struct.pack("<II", 0x43505443, 0x9282a981), struct.pack("<4f",1,2,3,4)]
    h[2] = h[16]+568
    planes = bytearray()
    for p in data:
        planes.extend(struct.pack("<QQ",h[2],len(p)))
        h[2] += len(p)
    path.write_bytes(expert.HEADER.pack(*h) + names + expert.ENTRY.pack(*row) +
                     planes + b"cptc16q5".ljust(568, b"\0") + b"".join(data))


class AdapterTest(unittest.TestCase):
    def test_import(self):
        with tempfile.TemporaryDirectory() as folder:
            src = Path(folder) / "input.rad"
            fixture(src)
            for rank in range(2):
                data = expert.export(src, NAME, rank)
                self.assertEqual(data[-128:], bytes(range(128*rank,128*(1+rank))))
                self.assertEqual(struct.unpack_from("<ff",data,32+8192),(1+rank*2,2+rank*2))
                dst = src.with_suffix(".rcptc")
                dst.write_bytes(data)
                subprocess.run([CLI, "inspect", dst], check=True)
            bad = bytearray(src.read_bytes())
            bad[-20] ^= 1
            src.write_bytes(bad)
            with self.assertRaises(ValueError):
                expert.export(src, NAME, 0)
            with self.assertRaises(ValueError):
                expert.export(src, NAME+"x", 0)

    def test_recipe(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            base = root / "data/recipes"
            base.mkdir(parents=True)
            (base / "qwen4-35b-a3b-iqr-v4-protected.recipe").write_text("PROTECTED")
            (base / "qwen4-35b-a3b-iqr-v4.recipe").write_text(
                "blk.40.ffn_*_exps.*.weight gptq\nblk.*.ffn_down_exps.*.weight gptq\n")
            recipe.generate(root, root/"out")
            rules = (root/"out/qwen4.recipe").read_text()
            self.assertLess(rules.index("PROTECTED"),rules.index("blk.40"))
            self.assertLess(rules.index("blk.40"),rules.index("tcq_lut=$CPTC_LUT"))
            values = list(map(int,(root/"out/cptc.lut").read_text().split()))
            self.assertEqual(len(values),65536)
            self.assertEqual(len(set(values)),63)


if __name__ == "__main__":
    unittest.main()
