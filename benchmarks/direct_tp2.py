"""Compare the pre-fusion TP2 CLI, the new explicit path and segmented graphs."""
from argparse import ArgumentParser
import json
from pathlib import Path
import re
import subprocess

from direct_decode import score


def expert_bytes(m, compact):
    """Bytes for both routed projections of a single layer, including alignment."""
    if m not in (1, 2, 3, 4):
        raise ValueError('only decode and verification packets supported')

    def align(n):
        return (n+255)//256*256

    rows = 8*m
    # IDs and inverse indices. The two projections reuse this buffer.
    header = 2*align(4*rows)
    if compact:
        header += align(rows*4*4)  # scales needed for the larger Down buffer
        inputs = m
    else:
        header += 1024 + align((rows+1)*8) + align(rows*16*4)
        inputs = rows
    return 2*header + inputs*2048 + rows*512 + rows*(512+1024)*2


def expected_saving(rows, depth):
    # The fixed fixture has no small prefill remainder at chunk 512.
    def saved(m):
        return expert_bytes(m, False)-expert_bytes(m, True)

    total = 0
    for row in rows:
        if row['stop'] != 'length' or 0 < row['input_tokens'] % 512 <= 4:
            raise ValueError('unexpected fixture shape or EOS')
        normal = row['output']-1-row['accepted']-row['rounds']
        if normal < 0:
            raise ValueError('invalid verification count')
        total += normal*saved(1) + row['rounds']*saved(depth+1)
    return total*40


def run(base, new, model, fixture, folder, depth):
    folder.mkdir(parents=True, exist_ok=False)
    counters = {}
    for name in ('a0','e0','g0','g1','e1','a1'):
        cmd = [base if name.startswith('a') else new, model, '--tp','2','--mtp',str(depth),
               '--chunk','512','--context','16384','--bf16-index','--max-new','96']
        if name.startswith('g'):
            cmd.append('--graph')
        log = folder/(name+'.log')
        with fixture.open('rb') as src, (folder/(name+'.jsonl')).open('wb') as dst, log.open('wb') as err:
            subprocess.run(cmd, stdin=src, stdout=dst, stderr=err, check=True)
        match = re.findall(r'^peer_projections=(\d+) peer_bytes=(\d+)$',log.read_text(),re.M)
        if len(match) != 1:
            raise ValueError(f'{name} missing peer counters')
        calls, size = map(int,match[0])
        counters[name] = dict(projections=calls, bytes=size)
    explicit = score(folder,fixture,['a0','e0','e1','a1'],depth,False)
    graphs = score(folder,fixture,['e0','g0','g1','e1'],depth,False,candidate_graph=True)
    delta = expected_saving(explicit['launches']['a0'], depth)
    for name, item in counters.items():
        before = counters['a0']
        expected = before['bytes'] if name.startswith('a') else before['bytes']-delta
        if not item['projections'] or item['projections'] != before['projections'] or item['bytes'] != expected:
            raise ValueError(f'{name} peer traffic mismatch')
        if name.startswith('g'):
            rows = graphs['launches'][name]
            # A request ending with a full speculative block may not need
            # the ordinary one-token graph until a later request.
            seen = set()
            for row in rows:
                required = {'spec'} if row['rounds'] else set()
                if row['output']-1 > row['rounds']+row['accepted']:
                    required.add('ordinary')
                if bool(row['capture_us']) != bool(required-seen):
                    raise ValueError(f'{name} missing initial capture or unexpected recapture')
                seen.update(required)
    return dict(order=list(counters), traffic=counters, bytes_saved=delta,
                explicit_vs_previous=explicit, graph_vs_explicit=graphs)


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('base', help='be4cab3 rcptc-direct executable')
    parser.add_argument('new', help='current rcptc-direct executable')
    parser.add_argument('model')
    parser.add_argument('fixture', type=Path, help='output of direct_decode.py prepare')
    parser.add_argument('folder', type=Path, help='new directory for local raw runs')
    parser.add_argument('--mtp', type=int, choices=range(4), default=0)
    args = parser.parse_args()
    result = run(args.base, args.new, args.model, args.fixture, args.folder, args.mtp)
    print(json.dumps(result, indent=2))
