"""Compare greedy prompt replays at two depths and across two builds."""
import argparse
from pathlib import Path
import json

from run_mtp import save, request, digest

PROMPTS = ["The capital of France is","中国的首都是","def fibonacci(n):\n",
           "A square has sides of length seven. Its area is"]


def replay(url,text):
    body = dict(model="qwen4",prompt=text,max_tokens=64,temperature=0,seed=0,
                return_token_ids=True,stream=True,stream_options={"include_usage":True})
    ids,done = [],False
    with request(url,"/v1/completions",body) as f:
        for line in f:
            if not line.startswith(b"data:"):
                continue
            if line[5:].strip()==b"[DONE]":
                done=True
                break
            event = json.loads(line[5:])
            for choice in event["choices"]:
                ids.extend(choice.get("token_ids",[]))
            if event.get("usage"):
                assert len(ids)==event["usage"]["completion_tokens"]
    if not done or not ids:
        raise ValueError("incomplete response")
    return ids


def diff(a,b):
    if a==b:
        return None
    return next((i for i,(x,y) in enumerate(zip(a,b)) if x!=y),min(len(a),len(b)))


def main(args):
    from serve import server
    result = {}
    for name,build in [("builtin",args.prefix),("host",args.host)]:
        for depth in (0,3):
            key = name+str(depth)
            folder = args.out/key
            folder.mkdir(parents=True)
            with server(folder,build,args.model,context=8192,depth=depth,kv=args.kv,
                        deterministic=args.deterministic) as url:
                samples = [replay(url,p) for p in PROMPTS]
                again = [replay(url,p) for p in PROMPTS[::-1]][::-1]
                if samples != again:
                    raise ValueError("replay diverged in "+key)
                result[key] = samples
                save(folder/"tokens.json",samples)
    summary = {k:[digest(x) for x in rows] for k,rows in result.items()}
    for a,b in [("builtin0","host0"),("builtin3","host3"),("builtin0","builtin3"),
                ("host0","host3")]:
        summary[a+"-"+b] = [diff(x,y) for x,y in zip(result[a],result[b])]
    save(args.out/"comparison.json",summary)
    print(json.dumps(summary,indent=2))
    for depth in ("0","3"):
        assert result["builtin"+depth] == result["host"+depth]


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for opt in ("prefix","host","model","out"):
        p.add_argument("--"+opt,type=Path,required=True)
    p.add_argument('--deterministic',action='store_true')
    p.add_argument('--kv',default='i4r')
    main(p.parse_args())
