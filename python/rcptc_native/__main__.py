"""Independent ROCm text generation smoke CLI."""
import argparse
from contextlib import ExitStack
import json
import hashlib
from pathlib import Path
import time
import torch
from tokenizers import Tokenizer
from .lookahead import add_options, from_options
from .model import EOS, Qwen4
from .chat import TEMPLATES, render
from .policy import Profile, select, calibrated
from .snapshot import Frame, identity
from .numerics import uniform, ordered_qsa, bf16_index
from .mtp import Draft, advance


def main():
    with ExitStack() as stack:
        run(stack)


def run(stack):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('model')
    p.add_argument('tokenizer', help='Qwen4 tokenizer.json')
    p.add_argument('prompt')
    p.add_argument('--tp', type=int, choices=(1, 2), default=1)
    p.add_argument('--tp-layout',choices=('input','output'),default='input',
                   help='input or output channel split of the routed TP2 Down projections')
    p.add_argument('--tp-overlap', action='store_true', help='submit TP2 transfers before independent projections')
    p.add_argument('--bf16-index',action='store_true',help='experimental QSA BF16 rounding with ordered reduction')
    p.add_argument('--ordered-qsa',action='store_true',help='fixed-order HIP sparse index scores')
    p.add_argument('--cpp',action='store_true',help='native C++ ATen greedy generation')
    p.add_argument('--moe-graphs',action='store_true',help='capture eligible TP1 Decode projections')
    p.add_argument('--attention-graphs',action='store_true',help='C++ Decode QSA preparation and TP1 GDN graphs')
    p.add_argument('--coalesce',action='store_true',help='C++ TP2 single-row peer packets')
    p.add_argument('--fused',action='store_true',help='HIP convolution and FWHT256')
    p.add_argument('--kv', choices=('i4r', 'bf16'), default='i4r')
    p.add_argument('--max-new', type=int, default=32)
    p.add_argument('--chunk', type=int, default=1024)
    p.add_argument('--uniform', action='store_true', help='same short-row math as the MTP control')
    mtp = p.add_mutually_exclusive_group()
    mtp.add_argument('--mtp', type=int, default=0, choices=(0, 1, 3), help='experimental fixed depth')
    mtp.add_argument('--calibration', type=Path, help='opt in to short-query MTP with local evidence')
    chat = p.add_mutually_exclusive_group()
    chat.add_argument('--raw', action='store_true')
    chat.add_argument('--template', choices=TEMPLATES,
                      help='Qwen4 no-think chat, optional text-only system turn, or legacy padding')
    p.add_argument('--profiles', type=Path, help='trusted JSON admission profiles for this checkpoint')
    p.add_argument('--reserve-mib', type=int, default=1024, help='margin per rank for admission')
    add_options(p, paged=False)
    args = p.parse_args()
    experiment = from_options(p, args, stack)
    tokenizer = Tokenizer.from_file(args.tokenizer)
    if tokenizer.token_to_id('<|im_start|>')!=248045 or tokenizer.token_to_id('<|im_end|>')!=248046:
        p.error('wrong Qwen4 tokenizer')
    # Existing calibration records were collected with the padded template.
    template = args.template or ('legacy' if args.calibration else 'qwen4')
    if args.raw:
        template = 'raw'
        tokens = tokenizer.encode(args.prompt, add_special_tokens=False).ids
    else:
        tokens = render(tokenizer, args.prompt, template)
    if not 0<len(tokens) or not 0<args.max_new<=1048576-len(tokens) or not 0<args.chunk<=32768:
        p.error('invalid input, generation limit or chunk size')
    start = time.monotonic()
    speculative = bool(args.mtp or args.calibration)
    if speculative and (args.tp!=1 or args.kv!='i4r' or args.profiles):
        p.error('draft controls require TP1 and fixed i4r')
    if args.attention_graphs and not args.cpp:
        p.error('--attention-graphs requires --cpp')
    if args.coalesce and not (args.cpp and args.tp==2):
        p.error('--coalesce requires --cpp --tp 2')
    if args.cpp and args.tp==2:
        args.tp_layout='output'
        args.ordered_qsa=True
    if args.tp_layout=='output' and (args.tp!=2 or args.profiles):
        p.error('output split requires TP2 and fixed configuration')
    if args.tp_overlap and args.tp_layout!='output':
        p.error('--tp-overlap requires --tp 2 --tp-layout output')
    if args.moe_graphs and args.tp!=1:
        p.error('MoE graphs require TP1')
    if args.cpp and (args.kv!='i4r' or args.profiles or speculative or experiment):
        p.error('C++ mode requires fixed i4r without speculation or lookahead')
    if args.bf16_index:
        args.ordered_qsa=True
    stack.callback(bf16_index.reset, bf16_index.set(args.bf16_index))
    if args.ordered_qsa and (experiment or args.profiles or speculative):
        p.error('ordered QSA requires fixed greedy inference without lookahead')
    stack.callback(ordered_qsa.reset, ordered_qsa.set(args.ordered_qsa))
    if args.fused:
        from .accelerate import fused
        stack.callback(fused.reset, fused.set(True))
    stack.callback(uniform.reset, uniform.set(args.uniform or speculative or args.cpp or args.ordered_qsa))
    policy = None
    if args.calibration:
        policy = calibrated(json.loads(args.calibration.read_text()),
                            identity(args.model, args.tokenizer), len(tokens)+args.max_new)
    if args.profiles:
        if args.reserve_mib<0:
            p.error('invalid reserve')
        with open(args.model, 'rb') as f:
            digest = hashlib.file_digest(f, 'sha256').hexdigest()
        profiles = [Profile(**item) for item in json.loads(args.profiles.read_text())
                    if item['weights']==digest]
        budgets = [torch.cuda.mem_get_info(i)[0]-args.reserve_mib*1024**2 for i in range(args.tp)]
        chosen = select(profiles, len(tokens)+args.max_new, budgets)
        args.kv = chosen.kv
    model = Qwen4(args.model, args.tp, args.kv, lookahead=experiment, tp_layout=args.tp_layout)
    model.group.overlap=args.tp_overlap
    if args.cpp:
        from .executor import Executor
        runner=Executor(model,fused=args.fused,graphs=args.moe_graphs,
                        attention_graphs=args.attention_graphs,coalesce=args.coalesce)
        ready=time.monotonic()
        generated,_=runner.generate(tokens,args.max_new,args.chunk)
        print(json.dumps(dict(kv=args.kv,tp=args.tp,executor='cpp',fused=args.fused,
                              template=template,coalesce=args.coalesce,attention_graphs=args.attention_graphs,
                              ordered_qsa=args.ordered_qsa,bf16_index=args.bf16_index,**runner.stats(),input_tokens=len(tokens),
                              output=tokenizer.decode(generated),ids=generated,
                              stop='eos' if generated[-1] in EOS else 'length',
                              load_s=ready-start,prefill_and_decode_s=time.monotonic()-ready),
                         ensure_ascii=False))
        return
    if args.moe_graphs:
        from .accelerate import MoEGraphs
        model.graphs=MoEGraphs(model)
    fallback = ''
    if args.mtp or (policy and min(policy.cost.values())<policy.cost[0]*(1-policy.margin)):
        try:
            model.draft = Draft(model)
        except (torch.OutOfMemoryError, KeyError) as exc:
            fallback = type(exc).__name__
    model.sync()
    ready = time.monotonic()
    frame = Frame('cli', (), {})
    for pos in range(0, len(tokens), args.chunk):
        frame = frame.append(model, tokens[pos:pos+args.chunk],
                             logits=pos+args.chunk>=len(tokens))
    frame = frame.next(model)
    generated = [frame.pending]
    first = time.monotonic()
    rounds = []
    while not frame.stop and len(generated)<args.max_new:
        remaining = args.max_new-len(generated)
        depth = 0
        if model.draft:
            if policy:
                rows = 4 if torch.cuda.mem_get_info()[0]>(512<<20) else 1
                depth = policy.choose(rows, remaining)
            else:
                depth = min(args.mtp, remaining-1)
        before = time.monotonic()
        retry = False
        try:
            frame, tokens_out, proposed, accepted = advance(model, frame, depth)
        except torch.OutOfMemoryError:
            if model.draft is None:
                raise
            fallback = 'verifier-memory'
            model.draft = None
            retry = True
        if retry:
            depth = 0
            frame, tokens_out, proposed, accepted = advance(model, frame, 0)
        generated.extend(tokens_out)
        if speculative:
            rounds.append(dict(depth=depth, proposed=proposed, accepted=accepted,
                               committed=len(tokens_out), seconds=time.monotonic()-before))
    end = time.monotonic()
    print(json.dumps(dict(kv=args.kv, tp=args.tp, template=template, input_tokens=len(tokens), output=tokenizer.decode(generated),
                          ids=generated, stop='eos' if generated[-1] in EOS else 'length',
                          **({'lookahead':experiment.summary()} if experiment else {}),
                          tp_layout=args.tp_layout, tp_overlap=args.tp_overlap, ordered_qsa=args.ordered_qsa, bf16_index=args.bf16_index, fused=args.fused,
                          graph_replays=model.graphs.replayed if model.graphs else 0,
                          uniform=uniform.get(), fallback=fallback, rounds=rounds,
                          load_s=ready-start, ttft_s=first-ready, generation_s=end-first,
                          peak_bytes=[torch.cuda.max_memory_allocated(d) for d in model.devices]),
                     ensure_ascii=False))


if __name__ == '__main__':
    main()
