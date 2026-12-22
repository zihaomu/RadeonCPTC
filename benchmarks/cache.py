"""Same-weight cache screening for the built-in gfx1201 service."""
import argparse
from pathlib import Path

from mtp_prompts import prompt
from run_mtp import checksum, measure, save
from serve import server


def main(args):
    rows = {}
    for kv in args.kv:
        folder = args.out/kv
        folder.mkdir(parents=True)
        print("Testing",kv,flush=True)
        with server(folder,args.prefix,args.model,context=args.length+1024,depth=3,kv=kv) as url:
            warm = checksum(url,"qwen4",8192)
            measure(url,"qwen4",folder,"warm",warm,"checksum",32)
            results = {}
            for task in args.tasks:
                ids,meta = prompt(url,"qwen4",task,args.length)
                save(folder/(task+"-task.json"),meta)
                row = measure(url,"qwen4",folder,task,ids,"task:"+task)
                results[task] = {k:row[k] for k in ("prompt_sha","output_sha","prefill","decode",
                                                      "ttft","e2e","output","accepted","submitted")}
                if rows:
                    assert results[task]["prompt_sha"] == next(iter(rows.values()))[task]["prompt_sha"]
            rows[kv] = results
            save(args.out/"summary.json",rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("prefix",type=Path)
    parser.add_argument("model",type=Path)
    parser.add_argument("out",type=Path)
    parser.add_argument("--length",type=int,default=32768)
    parser.add_argument("--tasks",nargs="+",default=["zh211","code212"])
    parser.add_argument("--kv",nargs="+",default=["i4r","seal-a","seal-b","seal-d"])
    main(parser.parse_args())
