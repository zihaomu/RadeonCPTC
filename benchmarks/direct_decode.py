"""Reproduce the decode fixture or compare uninstrumented Direct ABBA or BAAB launches."""
from argparse import ArgumentParser
from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path
from statistics import median

from direct import read
from direct_parallel import check_counters, prompts


def prepare(tokenizer, output):
    cases = prompts(tokenizer)
    short, middle, long = cases['check'][0], cases['check'][3], cases['scale'][0]
    rows = [short, short, middle, short, middle, short, long, long]
    output.write_text(''.join(' '.join(map(str, row)) + '\n' for row in rows))


def metrics(row):
    p, d = row['prefill_us'], row['decode_us']
    return dict(prefill=row['input_tokens']*1e6/p, decode=(len(row['ids'])-1)*1e6/d,
                seconds=(p+d)/1e6)


def launch(folder, name, inputs, depth, graph, reference):
    rows = read(folder/(name+'.jsonl'), inputs)
    for i, (row, oracle) in enumerate(zip(rows, reference)):
        check_counters(row, depth, graph)
        for k in ('ids', 'stop', 'accepted', 'proposed', 'rounds'):
            if row[k] != oracle[k]:
                raise ValueError(f'{name} row {i} differs in {k}')
    return rows


def summarize(values):
    result = dict(n=len(values), median=median(values), values=values)
    if len(values) >= 4:
        result['inner_range'] = [sorted(values)[1],sorted(values)[-2]]
    return result


def score(folder, fixture, names, depth, graph, *, baab=False, candidate_graph=False):
    if len(names) != 4 or len(set(names)) != 4:
        raise ValueError('four independent launches required')
    inputs = [list(map(int, line.split())) for line in fixture.read_text().splitlines()]
    if list(map(len, inputs)) != [128,128,2112,128,2112,128,8192,8192]:
        raise ValueError('invalid prompt order')
    ref = read(folder/(names[0]+'.jsonl'), inputs)
    if any(len(r['ids'])!=96 or r['stop']!='length' for r in ref):
        raise ValueError('fixed 96-token output required for this benchmark')
    for i,j in ((0,1),(1,3),(3,5),(2,4),(6,7)):
        if inputs[i]!=inputs[j] or ref[i]['ids']!=ref[j]['ids']:
            raise ValueError('repeated prompt or output differs')
    design = 'BAAB' if baab else 'ABBA'
    launches = {n:launch(folder,n,inputs,depth,graph or (candidate_graph and variant=='B'),ref)
                for n,variant in zip(names,design)}
    # Pair by prompt ordinal. Only the first request of each process is warmup.
    # Keep the actual launch sequence in the report, independent of the ratio.
    pairs = ((1,0), (2,3)) if baab else ((0,1), (3,2))
    groups = defaultdict(lambda: defaultdict(list))
    for a_index, b_index in pairs:
        control, candidate = names[a_index], names[b_index]
        for a,b in zip(launches[control][1:],launches[candidate][1:]):
            x,y = metrics(a), metrics(b)
            for key in x:
                ratio = x[key]/y[key] if key=='seconds' else y[key]/x[key]
                for group in ('all',str(a['input_tokens'])):
                    groups[group][key].append(ratio)
    def sample(row):
        values = {k:row[k] for k in ('input_tokens','prefill_us','decode_us','rounds',
                                     'proposed','accepted','stop','capture_us','replays')}
        digest = sha256(json.dumps(row['ids']).encode()).hexdigest()
        return dict(**values, output=len(row['ids']), output_sha256=digest)
    return dict(mtp=depth, graph=graph, candidate_graph=graph or candidate_graph,
                order=names, design=design,
                fixture_sha256=sha256(fixture.read_bytes()).hexdigest(),
                all_ids_stops_counters_match=True,
                speedup={g:{k:summarize(v) for k,v in values.items()} for g,values in groups.items()},
                launches={name:list(map(sample,rows)) for name,rows in launches.items()})


if __name__=='__main__':
    ap = ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest='action', required=True)
    command = sub.add_parser('prepare')
    command.add_argument('tokenizer')
    command.add_argument('fixture',type=Path)
    command = sub.add_parser('score')
    command.add_argument('folder',type=Path)
    command.add_argument('fixture',type=Path)
    command.add_argument('names',nargs=4,help='four JSONL file stems in launch order')
    command.add_argument('--baab',action='store_true',help='run order is BAAB instead of ABBA')
    command.add_argument('--mtp',type=int, choices=range(4), default=0)
    flags = command.add_mutually_exclusive_group()
    flags.add_argument('--graph',action='store_true',help='both versions replay graphs')
    flags.add_argument('--candidate-graph',action='store_true',help='only version B replays graphs')
    args = ap.parse_args()
    if args.action=='prepare':
        from tokenizers import Tokenizer
        prepare(Tokenizer.from_file(args.tokenizer),args.fixture)
    else:
        result = score(args.folder, args.fixture, args.names, args.mtp, args.graph,
                       baab=args.baab, candidate_graph=args.candidate_graph)
        print(json.dumps(result,indent=2))
