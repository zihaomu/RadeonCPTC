"""CPU-only target oracle for branch choice, rejection, EOS and rollback."""
import unittest
from rcptc_native.snapshot import Frame, identity
from rcptc_native.dflash import verify_paths
from rcptc_native.numerics import uniform, ordered_qsa, bf16_index


class Oracle:
    def step(self,prev,tokens):
        return dict(consumed=prev['consumed']+tuple(tokens))
    def batch(self,work):
        assert sum(len(ids) for _,ids,_ in work)<=4
        return [dict(self.step(prev,ids),verify=[x+1 for x in ids]) for prev,ids,_ in work]


class Verification(unittest.TestCase):
    def setUp(self):
        self.addCleanup(uniform.reset,uniform.set(True))
        self.frame=Frame('a',(5,6),{'consumed':(5,6)},pending=7,emitted=1)

    def test_snapshot_math_and_layout(self):
        legacy=identity(__file__,__file__)
        self.assertNotIn('tp_layout',legacy)
        self.assertEqual(legacy['path'],'qwen4-hc-bf16-a8-v1-uniform-v2')
        self.addCleanup(ordered_qsa.reset,ordered_qsa.set(True))
        self.assertNotEqual(identity(__file__,__file__),legacy)
        key=identity(__file__,__file__,tp=2,tp_layout='output')
        self.assertEqual(key['tp_layout'],'output')
        self.assertTrue(key['path'].endswith('-qsa-fma1'))
        with self.assertRaises(ValueError):
            identity(__file__,__file__,tp_layout='output')

    def test_index_mode(self):
        import torch
        from rcptc_native.attention import index_operand
        source=torch.tensor([1.001, 1.005, -0.001],dtype=torch.float32)
        self.assertIs(index_operand(source),source)
        self.addCleanup(bf16_index.reset,bf16_index.set(True))
        with self.assertRaises(ValueError):
            identity(__file__,__file__)
        self.addCleanup(ordered_qsa.reset,ordered_qsa.set(True))
        key=identity(__file__,__file__)
        self.assertTrue(key['bf16_index'])
        rounded=index_operand(source)
        self.assertEqual(rounded.dtype,torch.float32)
        self.assertTrue(torch.equal(rounded,source.bfloat16().float()))
        self.assertFalse(torch.equal(rounded,source))
        self.assertTrue(key['path'].endswith('-qsa-fma1'))

    def test_multiple_tiles_and_rollback(self):
        trial,ids,n,winner=verify_paths(Oracle(),self.frame,[[55,56,57,58,59],[8,9,10,11,12,99,100]])
        self.assertEqual((winner,n,ids),(1,5,[8,9,10,11,12,13]))
        self.assertEqual(trial.history,tuple(range(5,13)))
        self.assertEqual(trial.state['consumed'],trial.history)
        self.assertEqual(self.frame.state,dict(consumed=(5,6)))
        self.assertEqual(trial.pending,13)

    def test_all_and_none(self):
        for path,n in [([8,9,10,11,12,13,14],7),([1],0)]:
            trial,ids,accepted,_=verify_paths(Oracle(),self.frame,[path])
            self.assertEqual(accepted,n)
            self.assertEqual(ids,list(range(8,9+n)))
            self.assertEqual(trial.history,trial.state['consumed'])

    def test_eos_not_consumed(self):
        frame=Frame('a',(),{'consumed':()},pending=248043,emitted=1)
        trial,ids,n,_=verify_paths(Oracle(),frame,[[248044,12]])
        self.assertEqual((ids,n,trial.stop),([248044],1,'eos'))
        self.assertEqual(trial.state['consumed'],(248043,))


if __name__=='__main__':
    unittest.main()
