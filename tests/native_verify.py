"""CPU-only target oracle for branch choice, rejection, EOS and rollback."""
import unittest
from rcptc_native.snapshot import Frame
from rcptc_native.dflash import verify_paths
from rcptc_native.numerics import uniform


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
