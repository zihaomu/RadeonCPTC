"""Separate-process Qwen4 restart experiment. Model and store stay local."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import time
import torch
from tokenizers import Tokenizer
from rcptc_native.model import Qwen4
from rcptc_native.snapshot import Frame, Store, atomic, identity


def prompt(tokenizer, n):
    def ids(text):
        return tokenizer.encode(text, add_special_tokens=False).ids
    start = ids('<|im_start|>user\nPlease read the project notes below. The launch city is Paris.\n')
    body = ids('本次测试在 AMD Radeon 上执行，处理模型状态、队列和存储。批处理系统需要兼顾长请求和短请求，测试应记录输入和输出。\n')
    end = ids('\nThe launch city is Paris. What is the launch city? Reply with its name only.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n')
    if n<len(start)+len(end):
        raise ValueError('prompt too short')
    return start+(body*(n//len(body)+1))[:n-len(start)-len(end)]+end


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('action', choices=('base', 'save', 'resume'))
    p.add_argument('model')
    p.add_argument('tokenizer')
    p.add_argument('directory', type=Path)
    p.add_argument('--size', type=int, default=131072)
    p.add_argument('--tp', type=int, default=1)
    p.add_argument('--limit', type=int, default=8)
    args = p.parse_args()
    clock = time.monotonic
    start = clock()
    tokens = prompt(Tokenizer.from_file(args.tokenizer), args.size)
    key = identity(args.model, args.tokenizer, args.tp)
    store = Store(args.directory/'objects', key)
    latest = args.directory/'latest'
    m = Qwen4(args.model, tp=args.tp)
    executed = []
    step = m.step
    def measured(previous, ids, **kwargs):
        executed.append((previous.get('length', 0), len(ids)))
        return step(previous, ids, **kwargs)
    m.step = measured
    ready = clock()
    stats = dict(pid=os.getpid(), action=args.action, size=len(tokens),
                 input=hashlib.sha256(str(tokens).encode()).hexdigest(), key=key,
                 startup_s=ready-start)
    print('ready', stats, flush=True)
    scope = 'experiment'
    if args.action=='resume':
        frame = store.restore(latest.read_text(), scope)
        m.sync()
        if frame.history!=tuple(tokens) or frame.emitted!=1 or frame.pending is None:
            raise ValueError('wrong cursor')
        stats.update(restore_s=clock()-ready)
    else:
        frame = Frame(scope, (), {})
        for i in range(0, len(tokens), 2048):
            frame = frame.append(m, tokens[i:i+2048], logits=i+2048>=len(tokens))
            if len(frame.history)%8192==0:
                print('prefill', len(frame.history), clock()-ready, flush=True)
        frame = frame.next(m)
        stats.update(prefill_s=clock()-ready)
    ids = [frame.pending]
    if args.action=='save':
        before = clock()
        name = store.save(frame)
        atomic(latest, name.encode())
        stats.update(snapshot=name, save_s=clock()-before)
    else:
        while len(ids)<args.limit and not frame.stop:
            frame = frame.next(m)
            if len(ids)==1:
                stats.update(first_continuation_s=clock()-ready)
            ids.append(frame.pending)
    stats['executed_rows'] = sum(count for _, count in executed)
    if args.action=='resume':
        replay = sum(max(0, min(count, len(tokens)-pos)) for pos, count in executed)
        stats['history_replay'] = replay
        if replay or stats['executed_rows']!=len(ids)-1:
            raise ValueError('history replay or duplicate pending token')
    stats.update(ids=ids, stop=frame.stop or ('paused' if args.action=='save' else 'length'),
                 consumed=len(frame.history), peak_bytes=torch.cuda.max_memory_allocated())
    print(json.dumps(stats), flush=True)
    atomic(args.directory/(args.action+'.json'), json.dumps(stats).encode())
    if args.action=='resume':
        other = json.loads((args.directory/'save.json').read_bytes())
        if other['pid']==stats['pid'] or other['ids']!=ids[:1]:
            raise ValueError('same process or duplicated initial output')
        if (args.directory/'base.json').exists():
            base = json.loads((args.directory/'base.json').read_bytes())
            for field in ('input', 'ids', 'key', 'stop', 'consumed'):
                if base[field]!=stats[field]:
                    raise ValueError('divergence in '+field)


if __name__=='__main__':
    main()
