"""Client and auditor for paired B1 MTP experiments. Only contacts an existing server."""
import hashlib
import json
from pathlib import Path
import time
import urllib.request

EOG = (248046, 248044)
SHORT = 131072
LONG = 1048256
KEY = 'KV-1M-31D7'
KEY_IDS = [79852, 12, 16, 44, 12, 18, 16, 35, 22]


def final_span(ids):
    """Qwen4 completion text hides control tokens, sometimes mid-SSE chunk."""
    stop = next((i for i, tok in enumerate(ids) if tok in EOG), len(ids))
    start = 0
    for i, tok in enumerate(ids[:stop]):
        if tok == 248068:
            start = stop
        elif tok == 248069:
            start = i+1
    return start, stop


def digest(obj):
    return hashlib.sha256(json.dumps(obj, separators=(',', ':')).encode()).hexdigest()


def save(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False)+'\n')


def request(base, endpoint, payload=None):
    data = None if payload is None else json.dumps(payload, separators=(',', ':')).encode()
    req = urllib.request.Request(base+endpoint, data, {'Content-Type': 'application/json'})
    return urllib.request.urlopen(req, timeout=600)


def api(base, path, payload=None):
    with request(base, path, payload) as reply:
        return json.load(reply)


def encode(base, model, text):
    return api(base, '/tokenize', dict(prompt=text, model=model, add_special_tokens=False))['tokens']


def checksum(base, model, n, key=KEY):
    first, block, last = [encode(base, model, x) for x in (
        f'<|im_start|>system\nAnswer the question directly and exactly.<|im_end|>\n<|im_start|>user\nArchive checksum to remember: {key}.\n',
        'The archive tracks maintenance reports for highways, power lines, bridges, and ferries. Each inspector prepares a dated note after visiting the site, then records the next inspection.\n',
        '\nWhat exact archive checksum did I give at the beginning? Reply with that checksum only.<|im_end|>\n<|im_start|>assistant\n')]
    size = n-len(first)-len(last)
    if size <= 0:
        raise ValueError('short checksum context')
    return first+(block*(size//len(block)+1))[:size]+last


def positions(before, after):
    left = before.get('draft_positions', [])
    def diff(j, k, val):
        return val.get(k, 0) - (left[j][k] if j < len(left) else 0)
    return [[diff(j, k, item) for k in ('reached','accepted')]
            for j, item in enumerate(after.get('draft_positions', []))]


def suffix(ids):
    best = (0, 0)
    for p in range(1, min(32, len(ids)//3)+1):
        i = len(ids)-p
        while i and ids[i-1] == ids[i+p-1]:
            i -= 1
        if len(ids)-i >= 3*p:
            best = max(best, (len(ids)-i, -p))
    return [best[0], -best[1]]


def audit(meta, events):
    ids, pieces, arrivals, finishes = [], [], [], []
    usage = t = None
    for item in events:
        ev = item['event']
        if ev == '[DONE]':
            continue
        if 'error' in ev:
            raise ValueError(ev['error'])
        if ev.get('usage'):
            usage, t = ev['usage'], ev['timings']
        for c in ev.get('choices', []):
            if c['index'] != 0:
                raise ValueError('requires B1, single choice')
            tok = c.get('token_ids') or []
            ids.extend(tok)
            pieces.append(c.get('text') or '')
            if tok:
                arrivals.extend([item['ns']]*len(tok))
            if c.get('finish_reason') is not None:
                finishes.append(c['finish_reason'])
    if not (t and usage and arrivals and events[-1]['event'] == '[DONE]'):
        raise ValueError('incomplete SSE stream')
    before, after = meta['stats_before'], meta['stats_after']
    eos = next((i+1 for i, x in enumerate(ids) if x in EOG), None)
    n = len(ids)
    force, cap = meta['ignore_eos'], meta['max_tokens']
    hit, total = t.get('draft_n_accepted', 0), t.get('draft_n', 0)
    pos = positions(before, after)
    checks = dict(prompt=meta['context']==t['prompt_n']==usage['prompt_tokens'],
                  output=1 <= n <= cap and n == t['predicted_n'] == usage['completion_tokens'],
                  finish=finishes == ['length'] and n == cap or not force and finishes == ['stop'],
                  eos=force or eos is None or eos == n,
                  cache=usage['prompt_tokens_details']['cached_tokens']==0 and t['cache_n']==0,
                  preempt=before['preemptions']==after['preemptions'] and not t.get('preempted_ms'),
                  counts=0 <= hit <= total)
    text = ''.join(pieces)
    start, stop = final_span(ids)
    span = ids[start:stop]
    answer = meta.get('answer_text', KEY if span == KEY_IDS else text).strip() if span else ''
    exact = (span == KEY_IDS or ('answer_text' in meta and answer == KEY)) if meta['source']=='checksum' else None
    answer_s = (arrivals[stop-1]-meta['begin_ns'])/1e9 if exact else None
    return dict(case=meta['case'], prompt_sha=meta['prompt_sha'], output_sha=digest(ids),
                context=meta['context'], cap=cap, forced=force, output=n, finish=finishes, first_eos=eos,
                post_eos=n-eos if eos else 0, repetition=suffix(ids), submitted=total, accepted=hit,
                acceptance=hit/total if total else None, positions=pos, hit_gap=hit-sum(h for r,h in pos),
                depth3_gap=total-3*pos[0][0] if pos else total,
                prefill=t['prompt_per_second'], decode=t['predicted_per_second'],
                ttft=t['ttft_ms']/1000, decode_s=t['predicted_ms']/1000,
                e2e=(meta['end_ns']-meta['begin_ns'])/1e9, first_s=(arrivals[0]-meta['begin_ns'])/1e9,
                answer=answer, answer_tokens=len(span), exact_checksum=exact, checksum_s=answer_s,
                visible=text.strip(), unpaired_close=248069 in ids[:stop] and 248068 not in ids[:stop],
                checks=checks, valid=all(checks.values()))


def measure(base, model, out, case, ids, source, cap=256, force=False, logprobs=0):
    stat = '/stats?model='+model
    meta = dict(case=case, source=source, model=model, context=len(ids), max_tokens=cap,
                ignore_eos=force, prompt_sha=digest(ids), stats_before=api(base, stat))
    body = dict(model=model, prompt=ids, max_tokens=cap, temperature=0, seed=0,
                ignore_eos=force, stream=True, return_token_ids=True, stream_options={'include_usage': True})
    if logprobs:
        body['logprobs']=meta['logprobs']=logprobs
    print(time.strftime('%T'), 'START', out.name, case, len(ids), flush=True)
    events = []
    with (out/(case+'.sse.jsonl')).open('x') as f:
        meta['begin_ns'] = time.monotonic_ns()
        with request(base, '/v1/completions', body) as response:
            for line in response:
                if line.startswith(b'data:'):
                    part = line[5:].strip()
                    item = dict(ns=time.monotonic_ns(), event='[DONE]' if part == b'[DONE]' else json.loads(part))
                    events.append(item)
                    print(json.dumps(item, ensure_ascii=False), file=f, flush=True)
        meta['end_ns'] = time.monotonic_ns()
    # Wait outside the timed request for the scheduler snapshot to catch up.
    meta['snapshots'] = []
    for delay in (0, .12, .4, .7):
        time.sleep(delay)
        meta['stats_after'] = api(base, stat)
        pos = positions(meta['stats_before'], meta['stats_after'])
        meta['snapshots'].append(pos)
        t = next((ev['event']['timings'] for ev in events if isinstance(ev['event'],dict)
                  and ev['event'].get('usage')), {})
        if sum(h for r,h in pos) == t.get('draft_n_accepted', 0) and (not t.get('draft_n') or
                (pos and pos[0][0]*len(pos) == t['draft_n'])):
            break
    ids_out = [token for item in events if isinstance(item['event'],dict)
               for c in item['event'].get('choices',[]) for token in c.get('token_ids',[])]
    start, stop = final_span(ids_out)
    meta['answer_text'] = api(base,'/detokenize',dict(model=model,tokens=ids_out[start:stop]))['prompt']
    save(out/(case+'.json'), meta)
    row = audit(meta, events)
    save(out/(case+'-audit.json'), row)
    print(time.strftime('%T'), 'DONE', out.name, case, row['output'], row['finish'],
          round(row['prefill']), round(row['decode'],2), round(row['e2e'],2),
          row['accepted'],row['submitted'],row['positions'],flush=True)
    if not row['valid']:
        raise ValueError((case,row['checks']))
    return row
