"""Optional text adapter for rcptc-direct. The C++ engine accepts IDs directly."""
import argparse
import json
import subprocess
import sys

from .chat import TEMPLATES, render


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('binary')
    parser.add_argument('model')
    parser.add_argument('tokenizer', help='Compatible Qwen4 tokenizer.json')
    parser.add_argument('prompt', nargs='?', help='Otherwise read one request per line')
    parser.add_argument('--template', choices=TEMPLATES, default='qwen4')
    parser.add_argument('--context', type=int, default=8192)
    parser.add_argument('--max-new', type=int, default=192)
    parser.add_argument('--chunk', type=int, default=256)
    parser.add_argument('--tp', type=int, choices=(1, 2), default=1)
    parser.add_argument('--mtp', type=int, choices=range(4), default=0)
    parser.add_argument('--packed-prefill', action='store_true')
    parser.add_argument('--graph', action='store_true')
    parser.add_argument('--bf16-index', action='store_true')
    args = parser.parse_args()
    if args.tp == 2 and (args.graph or args.packed_prefill):
        parser.error('--graph and --packed-prefill only apply to TP1')
    if args.mtp and args.chunk <= args.mtp:
        parser.error('--chunk must be larger than --mtp')
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(args.tokenizer)
    command = [args.binary, args.model, '--max-new', str(args.max_new),
               '--context', str(args.context), '--chunk', str(args.chunk)]
    command.extend(['--tp', str(args.tp), '--mtp', str(args.mtp)])
    if args.packed_prefill:
        command.append('--packed-prefill')
    if args.graph:
        command.append('--graph')
    if args.bf16_index:
        command.append('--bf16-index')
    prompts = [args.prompt] if args.prompt is not None else sys.stdin
    with subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                          text=True, encoding='utf-8') as engine:
        for prompt in prompts:
            ids = render(tok, prompt.rstrip('\r\n'), args.template)
            print(*ids, file=engine.stdin, flush=True)
            line = engine.stdout.readline()
            if not line:
                raise SystemExit(f'engine stopped before replying (exit {engine.wait()})')
            item = json.loads(line)
            item['text'] = tok.decode(item['ids'], skip_special_tokens=True)
            print(json.dumps(item, ensure_ascii=False), flush=True)
        engine.stdin.close()
        if engine.wait():
            raise SystemExit(engine.returncode)


if __name__ == '__main__':
    main()
