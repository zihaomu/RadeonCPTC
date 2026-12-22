"""CPU coverage for RAD directory validation. No model or HIP required."""
from pathlib import Path
from unittest.mock import patch
import copy
import struct
import sys
import tempfile
import unittest

root = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(root/"runtime"),str(root/"integrations/radiance")]
from checkpoint import HEADER,ENTRY,PAIR,TABLE,TAG,directory,pin_inputs
sys.path.insert(0,str(root/"benchmarks"))
from checkpoint_diff import inventory,compare


def fixture():
    names = b"blk.0.ffn_down_exps.0.weight\0"
    h = [0]*32
    h[:2] = (0x31444152,2)
    h[8:10] = (HEADER.size,len(names))
    h[10] = h[12] = h[8]+h[9]
    h[13] = 1
    h[14:16] = (h[12]+ENTRY.size,5)
    h[16:18] = (h[14]+80,1)
    h[18] = h[20] = h[22] = h[16]+568
    parts = [bytes(524288), bytes(8192), TABLE, TAG, struct.pack("<4f",1,2,3,4)]
    h[23] = sum(map(len,parts))
    h[2] = h[22]+h[23]
    e = [0]*18
    e[4:7] = (2,2048,512)
    e[14:] = (5,0,h[22],h[23])
    descriptor = b"cptc16q5".ljust(568,b"\0")
    spans = bytearray()
    pos = h[22]
    for part in parts:
        spans.extend(PAIR.pack(pos,len(part)))
        pos += len(part)
    return h,bytearray(HEADER.pack(*h)+names+ENTRY.pack(*e)+spans+descriptor+b"".join(parts))


class CheckpointTest(unittest.TestCase):
    def test_checkpoint_diff(self):
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/"test.rad"
            h,raw=fixture()
            path.write_bytes(raw)
            old=inventory(path,full=False)
            candidate=copy.deepcopy(old)
            weight=next(iter(candidate["tensors"].values()))
            weight["offset"]+=128
            counts=compare(old,candidate)["comparison"]["routed_down"]
            self.assertEqual(counts["relocated"],1)
            self.assertEqual(counts["payload_identical"],1)
            raw[h[22]+10]^=1
            path.write_bytes(raw)
            result=compare(old,inventory(path,full=False))
            self.assertEqual(result["changed_planes"],{"routed_down/cptc16q5":{"0":1}})
            self.assertEqual(result["candidate"]["payload"],h[23])
            self.assertEqual(result["candidate"]["elements"],2048*512)
            weight["shape"][0]+=1
            with self.assertRaises(ValueError):
                compare(old,candidate)
            candidate["tensors"].clear()
            with self.assertRaises(ValueError):
                compare(old,candidate)

    def test_resume_identity(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for name in ("model.safetensors","gram.r0.test.bin","qwen4.recipe","cptc.lut","convert"):
                (root/name).write_bytes(b"start")
            (root/"model.safetensors.index.json").write_text(
                '{"weight_map":{"x":"model.safetensors"}}')
            files = (root,root,root,root/"convert",root/"out.rad")
            with self.assertRaises(ValueError):
                pin_inputs(*files,True)
            pin_inputs(*files,False)
            pin_inputs(*files,True)
            with patch("checkpoint.JOURNAL_THRESHOLD",32*1024**2):
                with self.assertRaises(ValueError):
                    pin_inputs(*files,True)
            with self.assertRaises(FileExistsError):
                pin_inputs(*files,False)
            for name in ("gram.r0.test.bin","model.safetensors","convert","cptc.lut","qwen4.recipe"):
                (root/name).write_bytes(b"other")
                with self.assertRaises(ValueError):
                    pin_inputs(*files,True)
                (root/name).write_bytes(b"start")

    def test_directory(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/"model.rad"
            h,data = fixture()
            path.write_bytes(data)
            self.assertTrue(directory(path,True,False)["checked_cptc_tables"])
            with self.assertRaises(ValueError):
                directory(path)
            for offset in (0,4,8,h[12]+24,h[12]+28,h[14]+16,h[16],h[22]+524288+8192,
                           len(data)-24):
                bad = data.copy()
                bad[offset] ^= 255
                path.write_bytes(bad)
                with self.assertRaises(ValueError,msg=offset):
                    directory(path,True,False)
            path.write_bytes(data[:-1])
            with self.assertRaises(ValueError):
                directory(path,True,False)


if __name__=="__main__":
    unittest.main()
