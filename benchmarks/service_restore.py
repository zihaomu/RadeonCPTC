"""Time startup, checkpoint creation and three ways to resume an identical cursor on Linux."""
from argparse import ArgumentParser
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import time


def io_count(pid, field):
    text = Path(f'/proc/{pid}/io').read_text()
    return int(dict(line.split(': ') for line in text.splitlines())[field])


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument('service')
    p.add_argument('model')
    p.add_argument('ids', type=Path, help='one line, first prediction must be non-EOS')
    p.add_argument('--tmp', type=Path, required=True, help='directory on the target SSD')
    p.add_argument('--tokens', type=int, default=8)
    args = p.parse_args()
    history = list(map(int, args.ids.read_text().split()))
    assert 256 <= len(history) <= 250000 and 1 <= args.tokens <= 128
    results = {}
    with TemporaryDirectory(dir=args.tmp) as root:
        def launch(name, ram, commands):
            cmd = [args.service, '--model', args.model, '--state-dir', root,
                   '--context', str(len(history)+2048), '--slots', '4', '--chunk', '512',
                   '--graph', '--bf16-index', '--ram-mib', str(ram)]
            start = time.monotonic()
            with subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                  stderr=subprocess.PIPE, text=True) as process:
                # The backend announces readiness after both identity hashing and model loading.
                for line in process.stderr:
                    print(line, end='', file=sys.stderr)
                    if line.startswith('Direct ready'):
                        break
                else:
                    raise RuntimeError('no engine ready event')
                results[name+'_startup_ms'] = (time.monotonic()-start)*1000
                outputs = []
                for label, request in commands:
                    data = json.dumps(request)
                    before = io_count(process.pid, 'read_bytes')
                    writes = io_count(process.pid, 'write_bytes')
                    begin = time.monotonic()
                    print(data, file=process.stdin, flush=True)
                    answer = json.loads(process.stdout.readline())
                    wall_ms = (time.monotonic()-begin)*1000
                    output, = answer.pop('outputs')
                    outputs.append(output)
                    results[label] = dict(**answer, wall_ms=wall_ms, consumed=output['consumed'],
                                          stop=output['stop'], output_tokens=len(output['ids']),
                                          kernel_read_bytes=io_count(process.pid,'read_bytes')-before,
                                          kernel_write_bytes=io_count(process.pid,'write_bytes')-writes)
                process.stdin.close()
                for line in process.stderr:
                    print(line, end='', file=sys.stderr)
                if process.wait():
                    raise RuntimeError('service failed while draining')
                return outputs

        saved, = launch('writer',0,[('save',dict(ids=history,max_new=1,save='base'))])
        assert saved['stop']=='length' and saved['consumed']==len(history)
        path, = Path(root).glob('*/base.state')
        # Evict only this experiment's synced checkpoint. Report /proc counters separately.
        with path.open('rb') as f:
            os.posix_fadvise(f.fileno(),0,0,os.POSIX_FADV_DONTNEED)
        resume = {'from':'base','max_new':args.tokens}
        cold, warm = launch('files',0,[('cold_file',resume),('warm_file',resume)])
        prime, ram, fresh = launch('cache',2048,[
            ('prime',resume),('ram',resume),('recompute',dict(ids=history,max_new=args.tokens+1))])
        assert cold == warm == prime == ram
        assert cold['consumed']==fresh['consumed'] and cold['stop']==fresh['stop']
        assert saved['ids']+cold['ids']==fresh['ids']
        for label in ('cold_file','warm_file','prime','ram'):
            assert results[label]['restored_tokens']==len(history)
            assert results[label]['replayed_prefix_tokens']==0
            expected = 0 if label=='ram' else path.stat().st_size
            assert results[label]['read_bytes']==expected
        results['input_tokens'] = len(history)
        results['matched_output_sha256'] = hashlib.sha256(json.dumps(fresh['ids']).encode()).hexdigest()
        print(json.dumps(results, indent=2))


if __name__ == '__main__':
    main()
