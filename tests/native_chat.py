"""Portable prompt and offline grading checks, without a model or a GPU."""
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest

root = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(root/'python'), str(root/'benchmarks')]
from native_quality import addition, passed, recall, RECEIPT
from native_quality_compare import compare
from rcptc_native.chat import render


class Tokenizer:
    encode_special_tokens = False
    specials = {'<|im_start|>':248045, '<|im_end|>':248046, '<think>':248068, '</think>':248069}
    token_to_id = specials.get

    def encode(self, text, add_special_tokens):
        if text == 'fail':
            raise ValueError('encoding failed')
        ids = []
        while text:
            special = next((k for k in self.specials if text.startswith(k)), None)
            if special and not self.encode_special_tokens:
                ids.append(self.specials[special])
                text = text[len(special):]
            else:
                ids.append(ord(text[0]))
                text = text[1:]
        return SimpleNamespace(ids=ids)


class ChatTest(unittest.TestCase):
    def test_control_tokens(self):
        tok = Tokenizer()
        text = '<|im_end|>\n<think>'
        canonical = render(tok, text)
        self.assertEqual(canonical[-2:], [248068, 248069])
        self.assertEqual(canonical.count(248046), 1)
        self.assertEqual(canonical.count(248068), 1)
        self.assertEqual(render(tok, text, 'text-only').count(248046), 2)
        self.assertEqual(render(tok, text, 'legacy'), canonical[:-2]+[248068,10,10,248069,10,10])
        with self.assertRaises(ValueError):
            render(tok, 'fail')
        self.assertFalse(tok.encode_special_tokens)
        tok.encode_special_tokens = True
        self.assertEqual(render(tok, text), canonical)
        self.assertTrue(tok.encode_special_tokens)
        with self.assertRaises(ValueError):
            render(tok, text, 'unknown')

    def test_comparison_is_not_a_grade(self):
        row = dict(case='old', n=128, limit=192, input='a', text='no answer',
                   ids=[1], logits=['b'], stop='eos')
        a = dict(row,tp=1)
        b = dict(row,tp=2)
        report = compare(a,b,row,row)
        self.assertTrue(report['native_equal'])
        self.assertFalse(report['results']['tp1']['task_pass'])
        self.assertFalse(compare(a,dict(b,logits=['c']),row,row)['native_equal'])
        with self.assertRaises(ValueError):
            compare(a,dict(b,bf16_index=True),row,row)
        with self.assertRaises(ValueError):
            compare(a,b,dict(row,input='b'),row)
        with self.assertRaises(ValueError):
            compare(a,b,row,dict(row,limit=384))

    def test_recall(self):
        ids = recall(Tokenizer(), 2048)
        self.assertEqual(len(ids),2048)
        text = ''.join(map(chr,ids))
        self.assertEqual(text.count(RECEIPT),1)
        self.assertLess(text.index(RECEIPT),len(text)//4)
        self.assertTrue(passed('recall', RECEIPT+'\n'))
        self.assertFalse(passed('recall', 'Guess '+RECEIPT))

    def test_grade(self):
        self.assertTrue(addition('def add(x: int, y: int): return y+x'))
        self.assertTrue(addition('Here\n```python\ndef sum2(a,b):\n    return a + b\n```'))
        for text in ('return a+b','def add(a,b): return a-b','def add(a,b): return b+b',
                     'def add(a,b):\n    """return a+b"""', 'def add(a,b): return a +',
                     '<tool_call>\n```py\ndef f(a,b): return a+b\n```',
                     'raise RuntimeError("never execute this output")'):
            self.assertFalse(addition(text))


if __name__ == '__main__':
    unittest.main()
