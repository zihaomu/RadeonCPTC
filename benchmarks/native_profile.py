"""No-hook controls and application-level CPU/HIP timelines for the independent executor."""
import argparse
from collections import Counter
from contextlib import ExitStack
import gzip
import json
from pathlib import Path
from time import perf_counter_ns
from unittest.mock import patch
import torch
from tokenizers import Tokenizer
from native_session import prompt
from rcptc_native import model, attention, weights, parallel
from rcptc_native.numerics import uniform
from rcptc_native.snapshot import Frame


def union(spans):
    end = total = 0
    for a, b in sorted(spans):
        total += max(0, b-max(a,end))
        end = max(end,b)
    return total


class Recorder:
    """Events use each device's own reference point, never a cross-device subtraction."""
    def __init__(self, runner):
        self.events, self.depth = [], 0
        self.origin = {}
        for dev in runner.devices:
            with torch.cuda.device(dev):
                self.origin[dev.index] = self.mark()
        runner.sync()
        self.start = perf_counter_ns()

    @staticmethod
    def mark():
        stamp = torch.cuda.Event(enable_timing=True)
        stamp.record()
        return stamp

    def wrap(self, fn, name):
        def call(*args,**kwargs):
            device = torch.cuda.current_device()
            start = perf_counter_ns()
            begin = self.mark()
            self.depth += 1
            try:
                return fn(*args,**kwargs)
            finally:
                self.depth -= 1
                end = self.mark()
                self.events.append((name, self.depth, device, start, perf_counter_ns(), begin, end))
        return call

    def install(self,stack):
        groups = [(model.Qwen4,'ple moe'),(model,'delta read_hc attention linear convolution'),
                  (attention,'pack gather hadamard linear rope'),(weights.Experts,'project'),
                  (weights,'invoke'),(parallel.ExpertGroup,'copy barrier reduce')]
        for obj, methods in groups:
            for key in methods.split():
                label = obj.__name__.split('.')[-1]+'.'+key
                stack.enter_context(patch.object(obj,key,self.wrap(getattr(obj,key),label)))

    def report(self):
        data = []
        rows = {}
        for label, depth, d, a, b, t, u in self.events:
            with torch.cuda.device(d):
                origin = self.origin[d]
                start,end = origin.elapsed_time(t),origin.elapsed_time(u)
            host_a,host_b=(a-self.start)/1e6,(b-self.start)/1e6
            data.append([label,depth,d,host_a,host_b,start,end])
            rows.setdefault(f'{d}/{label}', Counter()).update(
                calls=1, host_ms=(b-a)/1e6, stream_ms=end-start)
        return data,dict(inclusive=rows,host_union_ms=union((x[3],x[4]) for x in data),
                         stream_union_ms={d:union((x[5],x[6]) for x in data if x[2]==d)
                                          for d in self.origin})


def sample(m, prompt_ids, count, hooked):
    frame = Frame('measure',(),{})
    tokens = []
    trace = {}
    costs = {}
    for phase in ('prefill','decode'):
        m.sync()
        rec = Recorder(m) if hooked else None
        with ExitStack() as stack:
            if rec:
                rec.install(stack)
            start=perf_counter_ns()
            if phase=='prefill':
                for i in range(0,len(prompt_ids),2048):
                    frame=frame.append(m,prompt_ids[i:i+2048],logits=i+2048>=len(prompt_ids))
                frame=frame.next(m)
                tokens.append(frame.pending)
            else:
                for _ in range(count):
                    if frame.stop:
                        break
                    frame=frame.next(m)
                    tokens.append(frame.pending)
            m.sync()
            wall=(perf_counter_ns()-start)/1e6
        row=costs[phase]=dict(wall_ms=wall)
        if rec:
            trace[phase], report=rec.report()
            row.update(report, outside_host_spans_ms=max(0,wall-report['host_union_ms']))
    return tokens,costs,trace


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('model')
    p.add_argument('tokenizer')
    p.add_argument('directory', type=Path)
    p.add_argument('--tp',type=int,choices=(1,2),default=1)
    p.add_argument('--layout',choices=('input','output'),default='input')
    p.add_argument('--size',type=int,default=512)
    p.add_argument('--steps',type=int,default=2)
    args=p.parse_args()
    if args.steps<1 or args.size<1 or args.size+args.steps+1>1048576:
        p.error('invalid length')
    args.directory.mkdir(parents=True,exist_ok=False)
    uniform.set(True)
    ids=prompt(Tokenizer.from_file(args.tokenizer),args.size,'code')
    m=model.Qwen4(args.model,tp=args.tp,tp_layout=args.layout)
    baseline,_,_=sample(m,ids,args.steps,False)
    entries=[]
    for n in ('control1','control2','instrumented','control3'):
        tokens,costs,trace=sample(m,ids,args.steps,n=='instrumented')
        if tokens!=baseline:
            raise RuntimeError('profile changed output')
        if trace:
            with gzip.open(args.directory/'timeline.json.gz','wt') as f:
                json.dump(trace,f)
        entries.append(dict(name=n,**costs))
        print(n, *(round(costs[k]['wall_ms'],3) for k in ('prefill','decode')),flush=True)
    report=dict(tp=args.tp,layout=args.layout,transport=m.group.path,size=args.size,
                steps=len(baseline)-1,token_parity=True,runs=entries,
                timeline_columns=['label','depth','device','host_begin_ms','host_end_ms',
                                  'device_begin_ms','device_end_ms'])
    (args.directory/'summary.json').write_text(json.dumps(report,indent=2)+'\n')


if __name__=='__main__':
    main()
