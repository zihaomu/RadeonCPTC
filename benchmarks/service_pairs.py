"""Compare interleaved CLI and Rust ID launches without mixing prompt lengths."""
from argparse import ArgumentParser
from collections import defaultdict
from pathlib import Path
from statistics import median
import json


def paired(directory):
    runs = {}
    for name in ['a1','b1','b2','a2']:
        data=[json.loads(s) for s in (directory / (name + '.jsonl')).read_text().splitlines()]
        if len(data)!=11 or data[0]['input_tokens']!=128:
            raise ValueError(f'{name} needs one warmup and five pairs')
        runs[name]=data[1:]
    result={}
    for length in [8192,131072]:
        ratios=defaultdict(list)
        timings=defaultdict(list)
        for i in range(10):
            oracle=runs['a1'][i]
            if oracle['input_tokens']!=[8192,131072][i%2]:
                raise ValueError(f'bad input at {i}')
            if oracle['input_tokens']!=length:
                continue
            for name,data in runs.items():
                row=data[i]
                if any(row[k]!=oracle[k] for k in ['ids','stop','input_tokens']):
                    raise ValueError(f'{name}: output mismatch at {i}')
                pre=row['prefill_us']
                dec=row['decode_us']
                timings[name].append(dict(prefill=length*1e6/pre,
                    decode=(len(row['ids'])-1)*1e6/dec, seconds=(pre+dec)/1e6))
        for a,b in [('a1','b1'),('a2','b2')]:
            for left,right in zip(timings[a],timings[b]):
                for key in left:
                    ratios[key].append(right[key]/left[key])
        def summarize(values):
            return dict(n=len(values),median=median(values),
                        interval=[sorted(values)[1],sorted(values)[-2]],values=values)
        result[str(length)]=dict(candidate_over_cli={k:summarize(v) for k,v in ratios.items()},
            launches={name:{metric:median(r[metric] for r in rows)
                            for metric in rows[0]} for name,rows in timings.items()})
    return result


if __name__=='__main__':
    parser=ArgumentParser()
    parser.add_argument('folder',type=Path)
    print(json.dumps(paired(parser.parse_args().folder), indent=2))
