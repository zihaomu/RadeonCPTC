"""Compare the pre-fusion TP2 CLI, the new explicit path and segmented graphs."""
from argparse import ArgumentParser
import json
from pathlib import Path
import re
import subprocess

from direct_decode import score


def expert_bytes(m, compact):
    """Bytes for both routed projections of a single layer, including alignment."""
    if not 1 <= m <= 512:
        raise ValueError('expected one prefill chunk, decode or verification step')

    def align(n):
        return (n+255)//256*256

    rows = 8*m
    # IDs and inverse indices. The two projections reuse this buffer.
    header = 2*align(4*rows)
    if compact and m <= 4:
        header += align(rows*4*4)  # scales needed for the larger Down buffer
        inputs = m
    else:
        tiles = min(rows, (rows+15*256)//16)
        header += 1024 + align((tiles+1)*8) + align(rows*16*4)
        inputs = rows
    return 2*header + inputs*2048 + rows*512 + rows*(512+1024)*2


def expected_traffic(rows, depth, compact):
    """Predict each CLI counter including prefill, MTP draft heads and sampling.

    One target pass sends two packets per layer. Its final vocabulary
    projection sends 2048 BF16 values and receives one eight-byte candidate
    per sampled position. Only the last prefill chunk needs a sample.
    """
    calls = size = 0
    for row in rows:
        tokens = row['input_tokens']
        rounds = row['rounds']
        normal = row['output']-1-row['accepted']-rounds
        if row['stop'] == 'eos' and row.get('replays'):
            # A matched draft can end the round without a bonus token.
            ordinary = row['replays']-2*rounds
            if ordinary != normal and not (row['accepted'] and ordinary == normal+1):
                raise ValueError('inconsistent EOS counters')
            normal = ordinary
        elif row['stop'] != 'length':
            raise ValueError('need graph replay counters to account for EOS')
        if normal < 0 or tokens <= 0:
            raise ValueError('invalid token counts')
        for start in range(0, tokens, 512):
            size += 40*expert_bytes(min(512, tokens-start), compact)
            calls += 80
        size += 40*(normal*expert_bytes(1, compact) + rounds*expert_bytes(depth+1, compact))
        # Draft heads use one call per position, verification samples all
        # depth+1 positions in one call. Both use the split vocabulary.
        size += (1 + normal + rounds*(2*depth+1)) * (2048*2+8)
        calls += 1 + normal*81 + rounds*(81+depth)
    return dict(projections=calls, bytes=size)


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
    oracle = explicit['launches']['a0']
    previous = expected_traffic(oracle, depth, False)
    current = expected_traffic(oracle, depth, True)
    delta = previous['bytes']-current['bytes']
    for name, item in counters.items():
        expected = previous if name.startswith('a') else current
        if item != expected:
            raise ValueError(f'{name} peer traffic mismatch: {item} vs {expected}')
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
