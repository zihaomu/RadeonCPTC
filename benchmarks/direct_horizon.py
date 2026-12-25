"""Prepare and audit actual 128K and near-1M Direct retrieval requests."""
import argparse
import hashlib
import json
from pathlib import Path

from native_quality import RECEIPT, recall

LENGTHS = {'128k': 131072, '1m': 1048576 - 128}


def main():
    from tokenizers import Tokenizer
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('tokenizer')
    parser.add_argument('folder', type=Path)
    parser.add_argument('--run')
    parser.add_argument('--reference', type=Path)
    args = parser.parse_args()
    tok = Tokenizer.from_file(args.tokenizer)
    args.folder.mkdir(exist_ok=True, parents=True)
    if not args.run:
        for case, length in LENGTHS.items():
            ids = recall(tok, length)
            path = args.folder / (case + '.ids')
            path.write_text(' '.join(map(str, ids)) + '\n')
            print(case, len(ids), hashlib.sha256(path.read_bytes()).hexdigest())
        return

    result = json.loads((args.folder / (args.run + '.jsonl')).read_text())
    n = result['input_tokens']
    size = next(label for label, count in LENGTHS.items() if count == n)
    prompt = (args.folder / (size + '.ids')).read_text()
    if list(map(int, prompt.split())) != recall(tok, n):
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
    answer = text.rsplit('</think>', 1)[-1] if '</think>' in text else ''
    print(json.dumps(dict(run=args.run, size=size, text=text, receipt_in_output=RECEIPT in text,
                          receipt_after_thinking=RECEIPT in answer, tokens=len(ids),
                          prefill=n * 1e6 / result['prefill_us'],
                          decode=(len(ids) - 1) * 1e6 / result['decode_us'] if len(ids) > 1 else None,
                          reference=str(args.reference) if args.reference else None), ensure_ascii=False))


if __name__ == '__main__':
    main()
