"""Generate a separate, ordered set of training prompts for the draft selector."""
from argparse import ArgumentParser
from pathlib import Path

PROMPTS = (
    "Explain why an iron ship floats. Include an analogy for a child.",
    "用两段话解释彩虹形成的过程。",
    "Write a Rust function to find the longest consecutive run in a slice.",
    "Give four sample JSON objects describing deliveries with tracking IDs.",
    "Describe the movement of the tide in a letter to a sailor.",
    "Draft a three-day itinerary for a trip by bicycle through a valley.",
    "Give a complete example of a CSS grid with a header and footer.",
    "如何为十个人组织一次读书会？列出具体步骤。",
    "Simulate a short dialogue between an astronaut and mission control.",
    "Describe eight types of clouds and when they appear.",
    "Implement a breadth first traversal of a tree in Java.",
    "Explain the median and the mode to a class with twelve students.",
    "编写一个计算矩形面积和周长的 C++ 类，给出示例。",
    "Write a Bash script that lists the five largest files in the current directory.",
    "Write a poem about a pair of lost gloves at a skating rink.",
    "请给出五种表示感谢的日语句子，并逐一介绍用法。",
    "What is the difference between an iterator and a generator? Illustrate in Python.",
    "Build a markdown table of hex and binary for integers from 0 to 25.",
    "给出七天的植物浇水记录，每天记录湿度、温度和天气。",
    "Give a history of letterpress printing in three paragraphs.",
    "Explain the purpose of a database transaction and give an example.",
    "Generate a TOML configuration for a desktop application with keyboard shortcuts.",
    "Suggest steps to fix a squeaky door and describe the tools needed.",
    "用中文讲解归并排序在磁盘文件处理中的应用。",
    "Implement a command line argument parser for a temperature converter.",
    "Create three questions about the water cycle with answer keys.",
    "Write an invitation to the opening of a children's library.",
    "Summarize the advantages of buses and trams for city commuters.",
    "Show how to define a C struct for a calendar entry and print it.",
    "Explain the difference between watts and joules in plain language.",
    "请写一段关于登山的故事，主人公是一个第一次露营的小朋友。",
    "Display a table with the names and approximate radii of the planets.",
    "Write a JavaScript function that capitalizes every word and explain its edge cases.",
    "用英文和中文分别介绍一次博物馆志愿服务活动。",
    "Give a compact Python class for an immutable rational number.",
    "Describe five properties of ceramic glazes and why they matter.",
    "Generate an example YAML file defining six build stages.",
    "List ten tools a piano tuner uses and describe their purpose.",
    "Explain the role of cache locality with a nested loop example.",
    "给新同学写一封欢迎信，介绍图书馆、食堂、实验室和交通。",
    # Final eight prompts are diagnostic only, never used to fit coefficients.
    "Show a short function that computes the perimeter of a polygon.",
    "用通俗的话解释编程语言中闭包的含义和用途。",
    "Write a five step recipe for making vegetable stock.",
    "Write an XML example of a shopping basket with four items.",
    "List seven differences between a desert and a rainforest.",
    "Explain Newton's third law with examples from sports.",
    "Describe a visit to a railway museum in the first person.",
    "Create a C++ example showing how to overload the addition operator for a vector.",
)


if __name__ == "__main__":
    from rcptc_native.chat import render
    from tokenizers import Tokenizer
    from verification_mix import PROMPTS as HOLDOUT

    parser = ArgumentParser(description=__doc__)
    parser.add_argument("tokenizer")
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    tok = Tokenizer.from_file(args.tokenizer)
    rows = [tuple(render(tok, p)) for p in PROMPTS]
    if len(set(rows)) != len(rows) or set(rows).intersection(tuple(render(tok, p)) for p in HOLDOUT):
        raise ValueError("training set overlap")
    args.output.write_text("".join(" ".join(map(str, r)) + "\n" for r in rows))
