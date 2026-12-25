"""Prepare a non-repeated chat workload to check speculative decoding."""
from argparse import ArgumentParser
from pathlib import Path


PROMPTS = (
    "Give a short example of a stack and a queue.",  # warmup
    "用简体中文给新同事解释 GPU 上的线程、工作组和共享内存。用两个例子。",
    "Write a Python function to merge two sorted lists, followed by three tests.",
    "Generate a CSV with 15 rows. The columns are day, weekday and minutes. Start on Monday.",
    "将下面的话翻译成英语，再说明两个不同译法的语气差异。清晨，海边的渔船刚刚返航。",
    "Write an SQL query to find the three busiest stations in each region in a table called trips.",
    "Write a short story about a cartographer who discovers a trail that moves every night.",
    "List the first twenty multiples of 17. Show one multiplication per line.",
    "Explain how an operating system handles a page fault. Separate disk access from mapping changes.",
    "请用 JSON 输出三条测试用例，每条包含输入数组、排序后的期望值和测试目的。",
    "What is 6 times 9? Answer with only the number.",
    "Implement a Rust iterator over consecutive pairs in a slice. Give a usage example.",
    "Write a four-line poem about the winter sky.",
)


def main():
    from tokenizers import Tokenizer
    from rcptc_native.chat import render

    ap = ArgumentParser(description=__doc__)
    ap.add_argument("tokenizer")
    ap.add_argument("output", type=Path)
    args = ap.parse_args()
    tokenizer = Tokenizer.from_file(args.tokenizer)
    rows = [render(tokenizer, prompt) for prompt in PROMPTS]
    if len({tuple(row) for row in rows}) != len(rows):
        raise ValueError("duplicate chat prompt")
    args.output.write_text("".join(" ".join(map(str, row)) + "\n" for row in rows))


if __name__ == "__main__":
    main()
