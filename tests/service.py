"""Exercise the installed service on a loopback address with real weights."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import re
import socket
import subprocess
import time
import urllib.error
import urllib.request


def request(url,endpoint,body=None):
    payload = json.dumps(body).encode() if body is not None else None
    return urllib.request.urlopen(urllib.request.Request(url+endpoint,payload,
        {"Content-Type":"application/json"}),timeout=300)


def api(url,endpoint,body=None):
    with request(url,endpoint,body) as f:
        return json.load(f)


def exercise(url,args):
    info = api(url,"/server_info?model=qwen4")
    engine,server = info["engine"],info["server"]
    assert engine["tensor_parallel"] == args.tp and server["max_num_seqs"] == args.batch
    spec = engine["speculation"]
    assert spec["enabled"] == bool(args.mtp) and spec.get("depth",0) == args.mtp
    prompt = "The capital of France is"
    body = dict(model="qwen4",prompt=prompt,max_tokens=32,temperature=0,seed=0,
                return_token_ids=True)
    path = "/v1/completions"
    first = api(url,path,body)
    assert first["choices"][0]["text"].strip().startswith("Paris")
    print(json.dumps(dict(stage="first",usage=first["usage"],timings=first["timings"])),flush=True)
    chunks,done,usage = [],False,None
    with request(url,path,dict(body,stream=True,stream_options={"include_usage":True})) as f:
        for line in f:
            if not line.startswith(b"data:"):
                continue
            value = line[5:].strip()
            if value == b"[DONE]":
                done = True
                break
            item = json.loads(value)
            if item.get("usage"):
                usage = item["usage"]
            chunks.extend(c["text"] for c in item["choices"])
    assert done and usage["total_tokens"] == first["usage"]["total_tokens"]
    assert "".join(chunks) == first["choices"][0]["text"]
    chat = api(url,"/v1/chat/completions",dict(model="qwen4",temperature=0,max_tokens=128,
                messages=[dict(role="user",content="请只回答中国首都的名字。")]))
    assert "北京" in chat["choices"][0]["message"]["content"]
    invalid = {}
    for case,update in [("unknown",dict(model="missing")),("negative",dict(max_tokens=-7)),
                        ("overflow",dict(max_tokens=2147483648)),("zero",dict(max_tokens=0)),
                        ("oversize",dict(prompt=[1]*(args.context+1)))]:
        try:
            api(url,path,dict(body,**update))
            invalid[case] = 200
        except urllib.error.HTTPError as e:
            invalid[case] = e.code
    print(json.dumps(dict(stage="errors",statuses=invalid)),flush=True)
    assert invalid == dict(unknown=404,negative=400,overflow=400,zero=400,oversize=400)
    with request(url,path,dict(body,stream=True,ignore_eos=True,max_tokens=512)) as f:
        assert f.readline().startswith(b"data:")
    deadline = time.monotonic()+10
    while api(url,"/server_info?model=qwen4")["server"]["in_flight"]:
        if time.monotonic()>deadline:
            raise TimeoutError("request slot was not returned")
        time.sleep(0.1)
    prompts = [prompt,"The capital of Japan is","中国的首都是","The capital of Italy is"]
    def query(i):
        return api(url,path,dict(body,prompt=prompts[i%4],max_tokens=64))
    with ThreadPoolExecutor(max_workers=args.batch) as pool:
        start = time.monotonic()
        batch = list(pool.map(query,range(args.batch)))
        duration = time.monotonic()-start
    texts = [r["choices"][0]["text"].strip() for r in batch]
    expected = ["Paris","Tokyo","北京","Rome"]
    # Raw completions can restate the question before the answer. Require
    # the correct city to be the first of these four names in each reply.
    names = re.compile("|".join(map(re.escape,expected)))
    def city(text):
        match = names.search(text)
        return match.group() if match else None
    assert all(city(t)==expected[i%4] for i,t in enumerate(texts)), texts
    after = api(url,path,body)
    text = first["choices"][0]["text"]
    result = dict(stage="batch",tp=args.tp,seqs=args.batch,depth=args.mtp,kv=args.kv,
                  seconds=duration,tokens=sum(r["usage"]["completion_tokens"] for r in batch),
                  replay=text==after["choices"][0]["text"],
                  digest=hashlib.sha256(text.encode()).hexdigest(),timings=after["timings"])
    print(json.dumps(result),flush=True)
    assert result["replay"]
    if args.rounds:
        # Change the mix across and within bursts. Each result must still
        # belong to its own prompt. Finish with a fresh deterministic replay.
        def mixed(i):
            index = (i+i//args.batch)%4
            limit = (24,32,48,64)[(i+2*(i//args.batch))%4]
            response = api(url,path,dict(body,prompt=prompts[index],max_tokens=limit))
            choice = response["choices"][0]
            assert city(choice["text"]) == expected[index], (i,choice)
            count = response["usage"]["completion_tokens"]
            assert 0 < count <= limit
            assert choice["finish_reason"] in ("length","stop")
            return count
        start = time.monotonic()
        total = args.rounds*args.batch
        with ThreadPoolExecutor(max_workers=args.batch) as pool:
            counts = list(pool.map(mixed,range(total)))
        elapsed = time.monotonic()-start
        assert api(url,path,body)["choices"][0]["text"] == text
        print(json.dumps(dict(stage="mix",requests=total,seconds=elapsed,
                              tokens=sum(counts),replay=True)),flush=True)


def main(args):
    if not __debug__:
        raise RuntimeError("run with Python assertions enabled")
    if args.rounds < 0 or args.batch < 1:
        raise ValueError("invalid rounds or batch")
    report = json.loads(subprocess.check_output([args.cli,"doctor","--model",args.model]))
    devices = report["devices"]
    if len(devices) < args.tp:
        raise ValueError("too few visible devices for the requested TP")
    if args.tp == 2 and not (1 in devices[0]["peers"] and 0 in devices[1]["peers"]):
        raise ValueError("TP2 qualification requires bidirectional P2P")
    manifest = report["manifest"]
    assert {"rc-engine","rc-convert","rc-doctor","radeoncptc"} <= manifest["sha256"].keys()
    for name,digest in manifest["sha256"].items():
        with (args.cli.resolve().parent/name).open("rb") as stream:
            if hashlib.file_digest(stream,"sha256").hexdigest() != digest:
                raise ValueError(f"installation digest mismatch for {name}")
    print(json.dumps(dict(stage="installation",revision=manifest["revision"],
                          version=report["version"],tp=args.tp)),flush=True)
    with socket.socket() as s:
        s.bind(("127.0.0.1",0))
        port = s.getsockname()[1]
    cmd = [str(args.cli),"serve",str(args.model),"--port",str(port),"--tp",str(args.tp),
           "--batch",str(args.batch),"--context",str(args.context),"--mtp",str(args.mtp),
           "--kv",args.kv]
    url = f"http://127.0.0.1:{port}"
    with args.log.open("x") as log:
        start = time.monotonic()
        proc = subprocess.Popen(cmd,stdout=log,stderr=subprocess.STDOUT)
        try:
            while proc.poll() is None:
                if time.monotonic()-start > 300:
                    raise TimeoutError("startup")
                try:
                    if any(m["id"]=="qwen4" for m in api(url,"/v1/models")["data"]):
                        break
                except urllib.error.URLError:
                    pass
                time.sleep(0.25)
            else:
                raise RuntimeError("engine failed, see "+str(args.log))
            maps = Path(f"/proc/{proc.pid}/maps").read_text()
            assert all(name not in maps for name in ("libr4d.so","qwen4exp_fp8.so","libquant.so"))
            print(json.dumps(dict(stage="startup",seconds=time.monotonic()-start)),flush=True)
            exercise(url,args)
            if args.traffic_log:
                import traffic
                body = dict(model="qwen4",prompt="The capital of France is",
                            max_tokens=32,temperature=0,seed=0,return_token_ids=True)
                reference = api(url,"/v1/completions",body)["choices"][0]["token_ids"]
                traffic.exercise(url,args.traffic_log,args.bursts)
                after = api(url,"/v1/completions",body)["choices"][0]["token_ids"]
                assert reference and after==reference
                print(json.dumps(dict(stage="post_traffic",replay=True)),flush=True)
        finally:
            proc.terminate()
            try:
                proc.wait(30)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("cli",type=Path)
    p.add_argument("model",type=Path)
    p.add_argument("log",type=Path)
    p.add_argument("--tp",type=int,default=1)
    p.add_argument("--batch",type=int,default=1)
    p.add_argument("--context",type=int,default=8192)
    p.add_argument("--mtp",type=int,default=0)
    p.add_argument("--kv",default="i4r")
    p.add_argument("--rounds",type=int,default=0,
                   help="also run this many requests per client with mixed output limits")
    p.add_argument("--traffic-log",type=Path,help="run scheduled SSE bursts and write a new trace")
    p.add_argument("--bursts",type=int,default=8)
    main(p.parse_args())
