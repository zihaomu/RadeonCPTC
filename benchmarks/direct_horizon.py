"""Prepare and audit actual 128K and near-1M Direct retrieval requests."""
import argparse
import hashlib
import json
from pathlib import Path

from native_quality import RECEIPT, recall
from rcptc_native.chat import encode_text

LENGTHS = {'128k': 131072, '1m': 1048576 - 128}


def make_prompt(tok, size, extended):
    ids = recall(tok, size)
    if extended:
        original = encode_text(tok, '\nWhat is the receipt code for warehouse Birch? Reply with the code only.')
        question = encode_text(tok, '\nPrint the receipt code for warehouse Birch on the first line. '
                               'Then write a Python function to parse register lines like those above, '
                               'and ten complete unit tests. Include the code in full.')
        # Replace the question and trim exactly the extra length from
        # the distractors. Keep the marked receipt and chat suffix intact.
        end = next(i for i in range(size, len(question), -1) if ids[i-len(original):i] == original)
        ids[end-len(question):end] = question
    return ids


def main():
    from tokenizers import Tokenizer
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('tokenizer')
    parser.add_argument('folder', type=Path)
    parser.add_argument('--extended', action='store_true')
    parser.add_argument('--run')
    parser.add_argument('--reference', type=Path)
    args = parser.parse_args()
    tok = Tokenizer.from_file(args.tokenizer)
    args.folder.mkdir(exist_ok=True, parents=True)
    label = 'code-' if args.extended else ''
    if not args.run:
        for case, length in LENGTHS.items():
            ids = make_prompt(tok, length, args.extended)
            path = args.folder / (label + case + '.ids')
            path.write_text(' '.join(map(str, ids)) + '\n')
            print(case, len(ids), hashlib.sha256(path.read_bytes()).hexdigest())
        return

    result = json.loads((args.folder / (args.run + '.jsonl')).read_text())
    n = result['input_tokens']
    size = next(label for label, count in LENGTHS.items() if count == n)
    prompt = (args.folder / (label + size + '.ids')).read_text()
    if list(map(int, prompt.split())) != make_prompt(tok, n, args.extended):
        raise ValueError('wrong prompt')
    ids = result['ids']
    if not 1 <= len(ids) <= 128 or n + len(ids) - 1 > 1048576:
        raise ValueError('invalid generation budget')
    if result['stop'] != ('eos' if ids[-1] in (248044, 248046) else 'length'):
        raise ValueError('wrong stop reason')
    if args.reference:
        oracle = json.loads(args.reference.read_text())
        if any(oracle[key] != result[key] for key in ('input_tokens', 'ids', 'stop')):
            raise ValueError('greedy reference mismatch')
    text = tok.decode(ids, skip_special_tokens=False)
    answer = text.rsplit('</think>', 1)[-1].strip()
    print(json.dumps(dict(run=args.run, size=size, text=text, receipt_in_output=RECEIPT in text,
                          receipt_first_line=answer.split('\n', 1)[0].removesuffix('<|im_end|>').strip() == RECEIPT, tokens=len(ids),
                          prefill=n * 1e6 / result['prefill_us'],
                          decode=(len(ids) - 1) * 1e6 / result['decode_us'] if len(ids) > 1 else None,
                          reference=str(args.reference) if args.reference else None), ensure_ascii=False))


if __name__ == '__main__':
    main()
