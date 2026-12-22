"""Run paired, single-request Qwen4 GSM8K checks. Store raw responses locally."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import time


DATA_SHA256 = {
    "train":"17f347dc51477c50d4efb83959dbb7c56297aba886e5544ee2aaed3024813465",
    "test":"3730d312f6e3440559ace48831e51066acaca737f6eabec99bccb9e4b3c39d14",
}
PREFIX_SHA256 = "3cf849117459b31c233afeb93927982a8f1de7612006bd0742e74b2741c21c7d"
FEWSHOT = (6374, 3610, 957, 61, 742)
N = 1319


def sha(text):
    return hashlib.sha256(text.encode()).hexdigest()


def strict(text):
    match = re.search(r"#### (-?[0-9.,]+)",text)
    if not match:
        return None
    return match.group(1).replace(",","").removesuffix(".")


def samples(root):
    dataset = {}
    for name,digest in DATA_SHA256.items():
        raw = (root/(name+".jsonl")).read_bytes()
        if hashlib.sha256(raw).hexdigest()!=digest:
            raise ValueError("unrecognized GSM8K split "+name)
        dataset[name] = [json.loads(s) for s in raw.splitlines() if s.strip()]
    examples = [dataset["train"][i] for i in FEWSHOT]
    prefix = ("Below are five solved examples followed by a new question. Solve only the final "
              "question. Show your calculations and finish with a separate line in the format "
              "#### <number>.\n\n")
    prefix += "\n\n".join("Question: "+x["question"]+"\nAnswer: "+x["answer"] for x in examples)+"\n\n"
    if sha(prefix)!=PREFIX_SHA256 or len(dataset["test"])!=N:
        raise ValueError("protocol mismatch")
    return [(prefix+"Question: "+item["question"]+"\nAnswer:",strict(item["answer"]))
            for item in dataset["test"]]


def score(row,sample):
    prompt,gold = sample
    if not gold or row["prompt_sha256"]!=sha(prompt):
        raise ValueError("wrong question or missing target")
    response = row["response"]
    if (response["timings"]["cache_n"] or
            response["usage"].get("completion_tokens_details",{}).get("reasoning_tokens",0)):
        raise ValueError("unexpected prefix cache or thinking tokens")
    choice = response["choices"][0]
    text = choice["message"].get("content") or ""
    answer = strict(text)
    finish = choice["finish_reason"]
    if finish not in ("length","stop"):
        raise ValueError("unexpected finish reason")
    return dict(correct=finish=="stop" and answer==gold,missing=answer is None,
                truncated=finish=="length",digest=sha(text))


def collect(paths,questions):
    result = {}
    for path in paths:
        with path.open() as src:
            for line in src:
                row = json.loads(line)
                i = row["id"]
                if type(i) is not int or not 0<=i<len(questions) or i in result:
                    raise ValueError("invalid or duplicate question id")
                result[i] = score(row,questions[i])
    if len(result)!=len(questions):
        raise ValueError("incomplete results")
    return [result[i] for i in range(len(questions))]


def paired(left,right):
    import numpy as np
    if not left or len(left)!=len(right):
        raise ValueError("unpaired results")
    delta = np.array([int(b["correct"])-int(a["correct"]) for a,b in zip(left,right)])
    rng = np.random.default_rng(20261222)
    draws = rng.choice(len(delta),size=(5000,len(delta)))
    return dict(pairs=len(left),difference=float(delta.mean()),
                ci=np.quantile(delta[draws].mean(1),[.025,.975]).tolist(),
                regressed=np.flatnonzero(delta<0).tolist(),gained=np.flatnonzero(delta>0).tolist(),
                identical_text=sum(a["digest"]==b["digest"] for a,b in zip(left,right)))


def evaluate(questions,controls,candidate):
    arms = {k:collect(files,questions) for k,files in {**controls,"candidate":candidate}.items()}
    return dict(prefix_sha256=PREFIX_SHA256,source_sha256=DATA_SHA256,
                arms={k:{field:sum(row[field] for row in rows)
                         for field in ("correct","truncated","missing")} for k,rows in arms.items()},
                issue_ids={k:{field:[i for i,row in enumerate(rows) if row[field]]
                              for field in ("truncated","missing")} for k,rows in arms.items()},
                paired={k:paired(arms[k],arms["candidate"]) for k in controls})


def run(args,questions):
    from serve import server
    from run_mtp import api
    if not 0<=args.part<args.parts<=len(questions):
        raise ValueError("invalid part")
    args.out.mkdir(parents=True)
    ids = list(range(args.part,len(questions),args.parts))
    with server(args.out,args.prefix,args.model) as url, (args.out/"responses.jsonl").open("x") as f:
        for n,i in enumerate(ids,1):
            prompt,_ = questions[i]
            body = dict(model="qwen4",messages=[dict(role="user",content=prompt)],
                        max_tokens=2048,seed=0,temperature=0,
                        chat_template_kwargs=dict(enable_thinking=False))
            start = time.monotonic_ns()
            response = api(url,"/v1/chat/completions",body)
            row = dict(id=i,prompt_sha256=sha(prompt),start_ns=start,
                       end_ns=time.monotonic_ns(),response=response)
            print(json.dumps(row,ensure_ascii=False,allow_nan=False),file=f,flush=True)
            score(row,questions[i])
            if n%50==0 or n==len(ids):
                print(f"part {args.part}: {n}/{len(ids)}",flush=True)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("dataset",type=Path)
    subs=cli.add_subparsers(dest="cmd",required=True)
    r=subs.add_parser("run")
    r.add_argument("prefix",type=Path)
    r.add_argument("model",type=Path)
    r.add_argument("out",type=Path)
    r.add_argument("--part",type=int,default=0)
    r.add_argument("--parts",type=int,default=1)
    sc=subs.add_parser("score")
    sc.add_argument("--iqr",type=Path,nargs="+",required=True)
    sc.add_argument("--assembled",type=Path,nargs="+")
    sc.add_argument("--candidate",type=Path,nargs="+",required=True)
    args=cli.parse_args()
    questions=samples(args.dataset)
    if args.cmd=="run":
        run(args,questions)
    else:
        controls={"iqr":args.iqr}
        if args.assembled:
            controls["assembled"]=args.assembled
        print(json.dumps(evaluate(questions,controls,args.candidate),indent=2,allow_nan=False))
