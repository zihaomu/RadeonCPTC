"""Portable tests of the product CLI without HIP or model weights."""
import argparse
from pathlib import Path
import runpy
import sys
import unittest

root = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(root/"runtime"),str(root/"integrations/radiance")]
cli = runpy.run_path(str(root/"runtime"/"radeoncptc"))
config = cli["config"]


def params(**overrides):
    d = dict(model=Path("model.rad"),tp=2,batch=1,mtp=3,context=1048576,
             chunk=2048,kv="i4r",wire="wht6")
    return argparse.Namespace(**(d | overrides))


class ProductTest(unittest.TestCase):
    def test_tp2(self):
        cfg = config(params(),1234)
        m = cfg["models"]["qwen4"]
        self.assertEqual(cfg["server"]["host"],"127.0.0.1")
        self.assertEqual(m["placement"],"expert_tiered")
        self.assertTrue(m["no-prefix-cache"])
        self.assertEqual(m["max-model-len"],1048576)
        self.assertEqual(m["max-num-seqs"],1)
        self.assertEqual(m["num-speculative-tokens"],3)
        self.assertEqual(m["tp-wire"],"wht6")
        self.assertEqual(m["kv-cache-dtype"],"i4r")

    def test_limits(self):
        for change in (dict(batch=0),dict(context=1048577),dict(context=0),dict(chunk=-1)):
            with self.assertRaises(ValueError):
                config(params(**change),8000)
        for change in (dict(tp=1),dict(mtp=2),dict(chunk=4096),dict(batch=2)):
            with self.assertRaises(ValueError):
                config(params(kv="seal-d",**change),8000)
        for kv in ("seal-a","seal-b","seal-d"):
            self.assertEqual(config(params(kv=kv),8000)["models"]["qwen4"]["kv-cache-dtype"],kv)

    def test_tp1(self):
        m = config(params(tp=1,mtp=0,batch=4,context=8192),8000)["models"]["qwen4"]
        self.assertNotIn("tp-wire",m)
        self.assertEqual(m["max-num-seqs"],4)


if __name__=="__main__":
    unittest.main()
