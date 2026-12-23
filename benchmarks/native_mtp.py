"""Small paired native MTP experiment. Does not certify sampling or quality."""
import argparse
import json
import time
from pathlib import Path
from tokenizers import Tokenizer
from rcptc_native.model import Qwen4
from rcptc_native.numerics import uniform
from rcptc_native.snapshot import Frame, atomic, identity
from rcptc_native.mtp import Draft, advance
from rcptc_native.policy import Policy


def generate(model, tokens, depth, limit, policy=None):
    f = Frame('draft', (), {}).append(model, tokens).next(model)
    output = [f.pending]
    proposed = kept = steps = 0
    decisions = []
    start = time.monotonic()
    while not f.stop and len(output)<limit:
        n = min(limit-len(output)-1, depth)
        if policy is not None:
            # Alternate normal and restricted verifier budgets in the replay.
            rows = 1 if steps%5==4 else 4
            n = policy.choose(rows, limit-len(output))
        decisions.append(n)
        f, addition, count, accepted = advance(model, f, n)
        proposed += count
        kept += accepted
        output += addition
        steps += 1
    return dict(ids=output, steps=steps, proposed=proposed, accepted=kept,
                decisions=decisions, seconds=time.monotonic()-start)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('model')
    p.add_argument('tokenizer')
    p.add_argument('--limit', type=int, default=16)
    p.add_argument('--uniform', action='store_true')
    p.add_argument('--calibration', type=Path, help='save short-query evidence for opt-in CLI use')
    args = p.parse_args()
    if args.calibration and not args.uniform:
        p.error('calibration requires --uniform')
    if args.limit<2:
        p.error('limit must be at least two')
    uniform.set(args.uniform)
    tok = Tokenizer.from_file(args.tokenizer)
    m = Qwen4(args.model)
    examples = ['Write a Python addition function.', '请列举三个中国城市。', 'Count from 1 to 20.']
    prompts = [tok.encode('<|im_start|>user\n'+s+
                          '<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n',
                          add_special_tokens=False).ids for s in examples]
    baseline = [generate(m, prompt, 0, args.limit) for prompt in prompts]
    print(json.dumps(baseline), flush=True)
    held_out = tok.encode('<|im_start|>user\nList four prime numbers.<|im_end|>\n<|im_start|>assistant\n',
                          add_special_tokens=False).ids
    ref = generate(m, held_out, 0, args.limit)
    policy = Policy(sum(r['seconds'] for r in baseline)/
                    sum(len(r['ids'])-1 for r in baseline), min_samples=3)
    report = dict(schema=1, baseline_s=policy.cost[0], samples=[], holdout={},
                  max_context=max(map(len, prompts))+args.limit)
    m.draft = Draft(m)
    for depth in (1, 3):
        for i, tokens in enumerate(prompts):
            r = generate(m, tokens, depth, args.limit)
            equal = r['ids']==baseline[i]['ids']
            if len(r['ids'])>1:
                policy.observe(depth, r['seconds'], len(r['ids'])-1, equal)
                report['samples'].append(dict(depth=depth, seconds=r['seconds'],
                                              tokens=len(r['ids'])-1, same=equal))
            print(json.dumps(dict(depth=depth, case=i, same=equal, **r)), flush=True)
    for depth in (1, 3):
        trial = generate(m, held_out, depth, args.limit)
        report['holdout'][str(depth)] = trial['ids']==ref['ids']
        print(json.dumps(dict(depth=depth, case='holdout', same=trial['ids']==ref['ids'],
                              **trial)), flush=True)
    if len(policy.cost)==1:
        m.draft = None
    adaptive = generate(m, held_out, 0, args.limit, policy=policy)
    if args.calibration:
        if adaptive['ids']!=ref['ids']:
            raise RuntimeError('adaptive control diverged, refusing calibration')
        report['key'] = identity(args.model, args.tokenizer)
        atomic(args.calibration, json.dumps(report).encode())
    print(json.dumps(dict(control=ref, adaptive=adaptive, banned=sorted(policy.banned),
                          same=adaptive['ids']==ref['ids'])), flush=True)


if __name__=='__main__':
    main()
