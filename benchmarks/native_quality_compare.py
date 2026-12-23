"""Audit fixed-input native greedy answers and two external runtime controls offline."""
import argparse
import json
from pathlib import Path
from native_quality import passed, CASES, CODE_CASES


def compare(native, peer, control, reference):
    rows = (native, peer, control, reference)
    for key in ('case','input','n','limit'):
        if len({r[key] for r in rows}) != 1:
            raise ValueError(f'mismatched {key}')
    if native.get('bf16_index',False)!=peer.get('bf16_index',False):
        raise ValueError('mismatched native index mode')
    if (native['tp'], peer['tp']) != (1,2):
        raise ValueError('expected native TP1 followed by TP2')
    if any(not r['ids'] or len(r['ids'])>r['limit'] for r in rows):
        raise ValueError('invalid output length')
    trace = native['limit'] <= 256
    if trace and any(len(r['logits'])!=len(r['ids']) for r in rows[:2]):
        raise ValueError('missing per-step logits')
    keys = ('ids','stop','text') + (('logits',) if trace else ())
    match = all(native[k]==peer[k] for k in keys)
    scores = {}
    for name,r in zip(('tp1','tp2','same_weights','independent'),rows,strict=True):
        scores[name] = dict(steps=len(r['ids']),stop=r['stop'],task_pass=passed(r['case'],r['text']))
    return dict(case=native['case'],n=native['n'],input=native['input'],limit=native['limit'],
                trace=trace,native_equal=match,results=scores)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('tp1','tp2','control','reference'):
        p.add_argument(name,type=Path)
    p.add_argument('--cases',nargs='+',choices=CASES,default=list(CODE_CASES))
    p.add_argument('--sizes',nargs='+',type=int,default=[128,8192,131072])
    p.add_argument('--require-task',action='store_true')
    args = p.parse_args()
    folders = (args.tp1,args.tp2,args.control,args.reference)
    failed = False
    for case in args.cases:
        for size in args.sizes:
            filename = f'{case}-{size}.json'
            report = compare(*(json.loads((f/filename).read_text()) for f in folders))
            if report['case'] != case or report['n'] != size - 2*(case=='tight'):
                raise ValueError(f'wrong fixture in {filename}')
            print(json.dumps(report))
            failed |= not report['native_equal']
            if args.require_task:
                failed |= not all(report['results'][k]['task_pass'] for k in ('tp1','tp2'))
    if failed:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
