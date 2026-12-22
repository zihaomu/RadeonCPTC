"""Portable integrity tests for fresh checkpoint evaluation."""
import hashlib
import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"benchmarks"))
import gsm8k
import teacher
from verify_recipe import protected_pairs


class Evaluation(unittest.TestCase):
    def test_protected_pairs(self):
        rules=[f"blk.11.ffn_*_exps.{i}.weight cast dtype=bf16" for i in range(10)]
        self.assertEqual(protected_pairs("\n".join(rules)),{(11,i) for i in range(10)})
        for text in ("\n".join(rules[:-1]),"\n".join(rules+[rules[0]]),
                     "\n".join(rules).replace("blk.11.","blk.40.")):
            with self.assertRaises(ValueError):
                protected_pairs(text)

    def test_gsm8k(self):
        sample=("prompt","1200")
        answer = dict(message=dict(content="calculation\n#### 1,200."), finish_reason="stop")
        row = dict(id=0,prompt_sha256=gsm8k.sha(sample[0]),
                   response=dict(timings=dict(cache_n=0),usage={},choices=[answer]))
        self.assertTrue(gsm8k.score(row,sample)["correct"])
        answer["finish_reason"]="length"
        self.assertFalse(gsm8k.score(row,sample)["correct"])
        with self.assertRaises(ValueError):
            gsm8k.score(row,("changed",sample[1]))
        with tempfile.TemporaryDirectory() as d:
            part=Path(d)/"slice.jsonl"
            part.write_text(json.dumps(row)+"\n")
            for parts,samples in [([part,part],[sample]),([part],[sample,sample])]:
                with self.assertRaises(ValueError):
                    gsm8k.collect(parts,samples)

    def test_targets(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)
            for name,n in [("tokens.i32",32*257*4),("rows.f32",8192*8),
                           ("top.bin",8192*16*8),("logp.f16",8192*2*16)]:
                (root/name).write_bytes(bytes(n))
            docs=[dict(source=f"test-{i}",tokens=257,row0=i*256,score_from=0) for i in range(32)]
            spec=dict(format="radiance-kld-1",top=16,n_vocab=16,rows=8192,docs=docs)
            tokens=(root/"tokens.i32").read_bytes()
            ref=dict(documents=[d["source"] for d in docs],positions=8192,vocab=16,
                     token_hash=hashlib.sha256(tokens).hexdigest())
            (root/"kld.json").write_text(json.dumps(spec))
            teacher.metadata(root,ref)
            with self.assertRaises(ValueError):
                teacher.metadata(root,dict(ref,token_hash="incorrect"))
            docs[1]["score_from"]=1
            (root/"kld.json").write_text(json.dumps(spec))
            with self.assertRaises(ValueError):
                teacher.metadata(root,ref)


if __name__=="__main__":
    unittest.main()
