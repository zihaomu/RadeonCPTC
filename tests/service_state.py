"""Exercise the real Direct session protocol with process exit and private suffixes."""
from argparse import ArgumentParser
from pathlib import Path
from tempfile import TemporaryDirectory
import json
import subprocess


def main():
    p = ArgumentParser()
    p.add_argument('service')
    p.add_argument('model')
    p.add_argument('ids', type=Path, help='one line of prompt IDs with a non-EOS first prediction')
    p.add_argument('--library')
    p.add_argument('--tmp', type=Path, help='parent directory on the test SSD')
    p.add_argument('--chunk', type=int, default=512)
    p.add_argument('--tokens', type=int, default=8)
    p.add_argument('--tp', type=int, choices=[1, 2], default=1)
    args = p.parse_args()
    ids = list(map(int, args.ids.read_text().split()))
    n = args.tokens
    assert 256 <= len(ids) <= 250000 and 1 <= n <= 128
    cmd = [args.service, '--model', args.model, '--context', str(len(ids)+2048),
           '--slots', '4', '--chunk', str(args.chunk), '--tp', str(args.tp), '--bf16-index']
    if args.tp == 1:
        cmd.append('--graph')
    if args.library:
        cmd.extend(['--library', args.library])

    with TemporaryDirectory(dir=args.tmp) as root:
        def run(items, ram):
            text = ''.join(json.dumps(item) + '\n' for item in items)
            proc = subprocess.run(cmd + ['--state-dir', root, '--ram-mib', str(ram)],
                                  input=text, stdout=subprocess.PIPE, text=True, check=True)
            results = [json.loads(line) for line in proc.stdout.splitlines()]
            assert len(results) == len(items)
            return results

        # All model state and handles die between these two processes.
        saved, = run([dict(ids=ids, max_new=1, save='base')], 0)
        assert saved['written_bytes'] and saved['outputs'][0]['stop'] == 'length'
        tails = [[100], [200], [300]]
        branches = {'from':'base', 'branches':tails, 'max_new':n}
        items = [
            {'from':'base','max_new':n}, branches,
            {'from':'base','fork':tails[0], 'save':'child','max_new':n},
            branches, dict(ids=ids+tails[1], max_new=n, reuse=True),
            dict(ids=ids, max_new=n+1),
            *[dict(ids=ids+suffix, max_new=n) for suffix in tails],
        ]
        resume, group, child, rollback, reuse, ref, *individual = run(items, 2048)
        assert resume['read_bytes'] == saved['written_bytes']
        assert group['read_bytes'] == 0
        assert resume['restored_tokens'] == len(ids)
        aligned = len(ids) % args.chunk == 0
        for r in (group, child, rollback, reuse):
            assert r['restored_tokens'] == (len(ids) if aligned else 0)
        assert group['replayed_prefix_tokens'] == (0 if aligned else len(ids))
        assert (saved['outputs'][0]['ids'] + resume['outputs'][0]['ids']
                == ref['outputs'][0]['ids'])
        assert resume['outputs'][0]['stop'] == ref['outputs'][0]['stop']
        assert group['outputs'] == rollback['outputs'] == [i['outputs'][0] for i in individual]
        assert child['outputs'] == individual[0]['outputs'] and child['written_bytes']
        assert reuse['outputs'] == individual[1]['outputs']
        print(json.dumps(dict(restored=len(ids), bytes=resume['read_bytes'],
                              branches=3, rollback=True, replay=True, tp=args.tp)))


if __name__ == '__main__':
    main()
