"""Greedy task-level controls on exact token IDs. Never execute generated text."""
import argparse
import ast
import json
from pathlib import Path
import re

from rcptc_native.chat import wrap, encode_text

CODE_CASES = ('old', 'tight', 'equal', 'text')
CASES = CODE_CASES + ('recall',)
RECEIPT = 'MINT-4073'
QUESTION = 'Now write a Python function that returns the sum of two integers.'


def recall(tok, size):
    # A held-out retrieval control. Neither the question nor a suffix
    # repeats the answer. All distractors have different receipt codes.
    start = encode_text(tok, 'Read this warehouse register.\n')
    target = encode_text(tok, f'Warehouse Birch: receipt {RECEIPT}.\n')
    end = encode_text(tok, '\nWhat is the receipt code for warehouse Birch? Reply with the code only.')
    budget = size-len(wrap(tok, start+target+end))
    if budget < 32:
        raise ValueError('input too short for the retrieval control')
    lines = []
    i = 0
    placed = False
    while True:
        if not placed and len(lines) >= budget//8:
            lines.extend(target)
            placed = True
        if placed and len(lines) >= budget+len(target):
            break
        i += 1
        lines.extend(encode_text(tok, f'Warehouse D{i:05d}: receipt PINE-{(i*9973)%10000:04d}.\n'))
    x = wrap(tok, start+lines[:budget+len(target)]+end)
    if len(x)!=size:
        raise RuntimeError('wrong register budget')
    return x


def fixture(tok, case, size):
    if case not in CASES:
        raise ValueError(case)
    if case == 'recall':
        return recall(tok, size)
    start = encode_text(tok, 'Please read the project notes below. The launch city is Paris.\n')
    body = encode_text(tok, '本次测试在 AMD Radeon 上执行，处理模型状态、队列和存储。批处理系统需要兼顾长请求和短请求，测试应记录输入和输出。\n')
    end = encode_text(tok, '\n'+QUESTION)
    mode = {'old':'legacy', 'tight':'qwen4', 'equal':'qwen4', 'text':'text-only'}[case]
    length = size - (2 if case == 'tight' else 0)
    filler = length - len(wrap(tok, start+end, mode))
    if filler < 0:
        raise ValueError('input too short for template')
    tokens = wrap(tok, start+(body*(filler//len(body)+1))[:filler]+end, mode)
    if len(tokens)!=length:
        raise RuntimeError('wrong template budget')
    return tokens


def addition(text):
    # Narrow syntactic criterion, not functional verification. Do not accept
    # a docstring or a code sample that ends before the return statement.
    if re.search(r'<(?:\|)?(?:tool_call|tool_response|function_call|tool_result|invoke)\b', text, re.I):
        return False
    blocks = re.findall(r'```(?:python|py)?[ \t]*\n(.*?)(?:\n```|\Z)', text, re.S|re.I)
    for block in blocks or [text]:
        try:
            tree = ast.parse(block.strip())
        except (ValueError, SyntaxError, RecursionError):
            continue
        for fn in tree.body:
            if not isinstance(fn, ast.FunctionDef) or fn.decorator_list:
                continue
            args = fn.args.posonlyargs+fn.args.args
            if len(args)!=2 or fn.args.kwonlyargs or fn.args.vararg or fn.args.kwarg:
                continue
            if args[0].arg == args[1].arg:
                continue
            last = fn.body[-1]
            if not isinstance(last, ast.Return):
                continue
            expr = last.value
            if (isinstance(expr,ast.BinOp) and isinstance(expr.op,ast.Add)
                    and isinstance(expr.left,ast.Name) and isinstance(expr.right,ast.Name)
                    and {expr.left.id,expr.right.id} == {a.arg for a in args}):
                return True
    return False


def passed(case, text):
    return text.strip() == RECEIPT if case == 'recall' else addition(text)


def main():
    from tokenizers import Tokenizer
    import torch
    from native_parity import fingerprint
    from native_triad import trial
    from rcptc_native.executor import Executor
    from rcptc_native.model import Qwen4, EOS
    from rcptc_native.numerics import uniform, ordered_qsa, bf16_index
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('model')
    p.add_argument('tokenizer')
    p.add_argument('folder',type=Path)
    p.add_argument('--cases',nargs='+',choices=CASES,default=list(CODE_CASES))
    p.add_argument('--sizes',nargs='+',type=int,default=[128,8192,131072])
    p.add_argument('--max-new', type=int, default=192)
    p.add_argument('--tp',type=int,choices=[1,2],default=1)
    p.add_argument('--attention-graphs',action='store_true')
    p.add_argument('--bf16-index',action='store_true')
    p.add_argument('--coalesce',action='store_true')
    args = p.parse_args()
    if args.coalesce and args.tp != 2:
        p.error('--coalesce requires --tp 2')
    if args.max_new < 1:
        p.error('max-new must be positive')
    args.folder.mkdir(parents=True)
    uniform.set(True)
    ordered_qsa.set(True)
    bf16_index.set(args.bf16_index)
    tok = Tokenizer.from_file(args.tokenizer)
    model = Qwen4(args.model, tp=args.tp, tp_layout='output' if args.tp==2 else 'input')
    runner = Executor(model, fused=True, graphs=args.tp==1,
                      attention_graphs=args.attention_graphs, coalesce=args.coalesce)
    for n in args.sizes:
        for case in args.cases:
            x = fixture(tok,case,n)
            # Subtract an identical prefill for the short request to isolate
            # per-step transfer counts without hooks inside the model loop.
            if args.max_new > 256:
                # Long-budget controls keep IDs without allocating a full
                # vocabulary trace for every generated token.
                from native_focus import short_run
                row = short_run(runner, x, args.max_new, False)
                row['stop'] = 'eos' if row['ids'][-1] in EOS else 'length'
            elif n==128 and args.tp==2:
                from native_focus import short_run
                prefill = short_run(runner, x, 1, False)
                row = short_run(runner, x, args.max_new, True)
                assert prefill['ids']==row['ids'][:1]
                row['decode_counters'] = {k:v-prefill['delta'][k] for k,v in row['delta'].items()}
            else:
                row = trial(runner,x,args.max_new)
            text = tok.decode(row['ids'])
            row.update(n=len(x), case=case, input=fingerprint(torch.tensor(x)),
                       text=text, task_pass=passed(case,text), tp=args.tp, limit=args.max_new,
                       attention_graphs=args.attention_graphs, coalesce=args.coalesce,
                       bf16_index=args.bf16_index)
            with (args.folder/f'{case}-{n}.json').open('x') as f:
                json.dump(row,f,ensure_ascii=False)
            print(case,len(x),len(row['ids']),row['stop'],row['task_pass'],flush=True)


if __name__=='__main__':
    main()
