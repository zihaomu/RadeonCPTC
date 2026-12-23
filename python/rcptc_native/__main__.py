"""Independent ROCm text generation smoke CLI."""
import argparse
import json
import hashlib
from pathlib import Path
import time
import torch
from tokenizers import Tokenizer
from .model import EOS, Qwen4
from .policy import Profile, select


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('model')
    p.add_argument('tokenizer', help='Qwen4 tokenizer.json')
    p.add_argument('prompt')
    p.add_argument('--tp', type=int, choices=(1, 2), default=1)
    p.add_argument('--kv', choices=('i4r', 'bf16'), default='i4r')
    p.add_argument('--max-new', type=int, default=32)
    p.add_argument('--chunk', type=int, default=1024)
    p.add_argument('--raw', action='store_true')
    p.add_argument('--profiles', type=Path, help='trusted JSON admission profiles for this checkpoint')
    p.add_argument('--reserve-mib', type=int, default=1024, help='margin per rank for admission')
    args = p.parse_args()
    tokenizer = Tokenizer.from_file(args.tokenizer)
    if tokenizer.token_to_id('<|im_start|>')!=248045 or tokenizer.token_to_id('<|im_end|>')!=248046:
        p.error('wrong Qwen4 tokenizer')
    text = args.prompt if args.raw else (
        '<|im_start|>user\n'+args.prompt+'<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n')
    tokens = tokenizer.encode(text, add_special_tokens=False).ids
    if not 0<len(tokens) or not 0<args.max_new<=1048576-len(tokens) or not 0<args.chunk<=32768:
        p.error('invalid input, generation limit or chunk size')
    start = time.monotonic()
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
    model = Qwen4(args.model, args.tp, args.kv)
    ready = time.monotonic()
    state = {}
    for pos in range(0, len(tokens), args.chunk):
        state = model.step(state, tokens[pos:pos+args.chunk], logits=pos+args.chunk>=len(tokens))
    generated = []
    for index in range(args.max_new):
        token = state['logits'].argmax().item()
        generated.append(token)
        if index==0:
            first = time.monotonic()
        if token in EOS or index+1==args.max_new:
            break
        state = model.step(state, [token])
    end = time.monotonic()
    print(json.dumps(dict(kv=args.kv, tp=args.tp, input_tokens=len(tokens), output=tokenizer.decode(generated),
                          ids=generated, stop='eos' if generated[-1] in EOS else 'length',
                          load_s=ready-start, ttft_s=first-ready, generation_s=end-first,
                          peak_bytes=[torch.cuda.max_memory_allocated(d) for d in model.devices]),
                     ensure_ascii=False))


if __name__ == '__main__':
    main()
