"""Summarize a drained RCPTC_TRACE_SCHEDULER=1 stderr stream without retaining text or IDs."""
from argparse import ArgumentParser
from collections import Counter
import json
from pathlib import Path
from statistics import median


def summarize(lines):
    live = {}
    seen = set()
    events = Counter()
    sizes = Counter()
    waiting, decode, prefill, gaps = [], [], [], []
    previous, max_shared = 0, 0
    for line in lines:
        if not line.startswith('scheduler '):
            continue
        row = json.loads(line[10:])
        name = row['event']
        events[name] += 1
        h = row.get('handle')
        if name == 'admit':
            if h in seen:
                raise ValueError('handle reused')
            seen.add(h)
            live[h] = row['restored']
            max_shared = max(max_shared,row['shared_pages'])
            waiting.append(row['queued_us'])
        elif name in ('finish','cancel'):
            if live.pop(h) != row['position']:
                raise ValueError('cursor changed on retirement')
        elif name == 'step':
            if row['batch'] != events['step']:
                raise ValueError('lost or reordered batch')
            items = row['items']
            n = len(items)
            if not n or len({i['handle'] for i in items}) != n:
                raise ValueError('empty or duplicate batch')
            if row['decode']:
                if row['rows'] != n:
                    raise ValueError('invalid decode row count')
                sizes[n] += 1
                decode.append(row['step_us'])
            else:
                if n != 1:
                    raise ValueError('unexpected prefill batching')
                prefill.append(row['step_us'])
            for i in items:
                key = i['handle']
                advanced = i['count'] if row['decode'] else row['rows']
                if live[key]+advanced != i['position']:
                    raise ValueError('invalid cursor')
                live[key] = i['position']
            if previous:
                # Wall time between two completions minus the latter synchronous call.
                # This includes trace, frontend, backpressure and idle time, not just scheduling.
                gaps.append(row['wall_us']-previous-row['step_us'])
            previous = row['wall_us']
        else:
            raise ValueError('unknown event')
    if live or not seen:
        raise ValueError('no trace or missing retirement')

    def stats(values):
        return dict(n=len(values),median=median(values),maximum=max(values)) if values else None

    return dict(events=dict(events),decode_batches_by_requests=dict(sorted(sizes.items())),
                maximum_shared_pages=max_shared,admission_wait_us=stats(waiting),
                prefill_step_us=stats(prefill),decode_step_us=stats(decode),
                between_calls_wall_us=stats(gaps))


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('trace',type=Path)
    with parser.parse_args().trace.open() as log:
        print(json.dumps(summarize(log),indent=2))
