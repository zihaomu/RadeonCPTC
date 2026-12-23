"""Exercise mixed Qwen4 requests and partial prefix reuse on a real device."""
import argparse
import json
from tokenizers import Tokenizer
from native_session import prompt
from rcptc_native.model import Qwen4
from rcptc_native.numerics import uniform
from rcptc_native.scheduler import Scheduler


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('model')
    p.add_argument('tokenizer')
    args = p.parse_args()
    uniform.set(True)
    m = Qwen4(args.model)
    tok = Tokenizer.from_file(args.tokenizer)
    seq = prompt(tok, 8192)
    short = prompt(tok, 96)
    calls = []
    batch = m.batch
    def measured(work):
        calls.append([len(tokens) for _, tokens, _ in work])
        return batch(work)
    m.batch = measured
    s = Scheduler(m, rows=4096, chunk=2048, queue=1, prefixes=8)
    producer = s.submit('a', seq+[198], 2)
    s.tick()
    small = s.submit('b', short, 2)
    s.tick()
    if s.drain(small)[:2]!=([57590], ''):
        raise RuntimeError('late arrival missed its first output')
    s.tick()
    if s.drain(small)[:2]!=([248046], 'eos'):
        raise RuntimeError('short decode failed')
    hit = s.submit('a', seq, 2)
    miss = s.submit('b', seq, 2)
    if not s.cancel(miss) or s.drain(miss)!=([], 'cancel', 0):
        raise RuntimeError('cross-domain prefix leak')
    s.tick()
    if not s.cancel(producer) or s.drain(producer)[0]:
        raise RuntimeError('cancel did not isolate producer')
    if s.tick()!=0:
        raise RuntimeError('advanced despite queue pressure')
    first, _, reused = s.drain(hit)
    if reused!=6144 or first!=[57590]:
        raise RuntimeError('wrong complete prefix or sampled token')
    s.tick()
    last, stop, _ = s.drain(hit)
    independent = Scheduler(m, rows=2048, chunk=2048, prefixes=0)
    ref = independent.submit('a', seq, 2)
    compare = []
    while independent.tick():
        more, final, _ = independent.drain(ref)
        compare.extend(more)
        if final:
            break
    if first+last!=compare or stop!=final or s.live:
        raise RuntimeError('partial hit differs from standalone execution')
    print(json.dumps(dict(prompt=len(seq), reused=reused, recomputed=len(seq)-reused,
                          other_domain=0, ids=compare, stop=stop, rows=calls)))


if __name__=='__main__':
    main()
