"""Short scheduled SSE load test against the local test service. No private prompts."""
from concurrent.futures import ThreadPoolExecutor
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import sys
import time

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"benchmarks"))
from run_mtp import api, checksum, request


def percentiles(values):
    ordered = sorted(values)
    return {f"p{q}":ordered[math.ceil(len(ordered)*q/100)-1] for q in (50,95)}


def plan(bursts):
    # Fixed offsets let fast and intentionally slow readers overlap. One
    # stream in each burst leaves after receiving its first token.
    for group in range(bursts):
        for j,length in enumerate((256,2048,256,6144,2048,256,256,256)):
            client = "leave" if j==0 else "slow" if j==2 else "regular"
            yield dict(index=8*group+j,planned=2.0*group+.01*j,length=length,client=client)


def stream(url,start,case,prompt):
    record = dict(case,chunks=[],status="error")
    body = dict(model="qwen4",prompt=prompt,max_tokens=128 if case["client"]=="leave" else 32,
                stream=True,stream_options={"include_usage":True},temperature=0,seed=0,
                return_token_ids=True)
    ids = []
    try:
        time.sleep(max(0,start+case["planned"]-time.monotonic()))
        record["sent"] = time.monotonic()-start
        with request(url,"/v1/completions",body) as response:
            for line in response:
                now = time.monotonic()-start
                if not line.startswith(b"data:"):
                    continue
                data = line[5:].strip()
                if data == b"[DONE]":
                    if (len(ids) != record["tokens"] or not ids or
                            record["finish"] not in ("length","stop")):
                        raise ValueError("inconsistent token stream")
                    record["status"] = "complete"
                    break
                event = json.loads(data)
                for choice in event["choices"]:
                    if choice.get("finish_reason"):
                        record["finish"] = choice["finish_reason"]
                    if not choice.get("token_ids"):
                        continue
                    ids.extend(choice["token_ids"])
                    record["chunks"].append([now,len(ids)])
                if ids and case["client"]=="leave":
                    record["status"]="disconnected"
                    return record
                if event.get("usage"):
                    if event["usage"]["prompt_tokens"]!=case["length"]:
                        raise ValueError("unexpected prompt length")
                    record["tokens"] = event["usage"]["completion_tokens"]
                    record["server_ttft_ms"] = event["timings"]["ttft_ms"]
                if case["client"]=="slow":
                    time.sleep(.025)
            else:
                raise ValueError("stream ended without DONE")
    except Exception as exc:
        record["error"]=str(exc)
    finally:
        record["end"]=time.monotonic()-start
        record["digest"]=hashlib.sha256(json.dumps(ids).encode()).hexdigest()
    return record


def snapshot(url):
    stats = api(url,"/stats?model=qwen4")
    return {k:stats[k] for k in ("in_flight","waiting","running","kv_tokens_used","kv_bytes_used")}


def exercise(url,path,bursts):
    if bursts<=0:
        raise ValueError("bursts must be positive")
    jobs = list(plan(bursts))
    prompts = {n:checksum(url,"qwen4",n) for n in sorted({p["length"] for p in jobs})}
    base = snapshot(url)
    samples = []
    with path.open("x") as log, ThreadPoolExecutor(max_workers=16) as pool:
        start = time.monotonic()+.1
        futures = [pool.submit(stream,url,start,p,prompts[p["length"]]) for p in jobs]
        while True:
            sample = snapshot(url)
            samples.append(dict(sample,t=time.monotonic()-start))
            if all(f.done() for f in futures):
                break
            time.sleep(.05)
        entries = [f.result() for f in futures]
        deadline = time.monotonic()+15
        while sample!=base and time.monotonic()<deadline:
            time.sleep(.1)
            sample = snapshot(url)
        complete = [r for r in entries if r["status"]=="complete"]
        span = max(r["end"] for r in entries)-min(r["sent"] for r in entries)
        tokens = sum(r["tokens"] for r in complete)
        result = dict(stage="traffic",counts=dict(Counter(r["status"] for r in entries)),
                      finishes=dict(Counter(r["finish"] for r in complete)),seconds=span,
                      completed_tokens=tokens,tokens_per_second=tokens/span,
                      peak_waiting=max(s["waiting"] for s in samples),
                      peak_running=max(s["running"] for s in samples),
                      peak_kv_tokens=max(s["kv_tokens_used"] for s in samples),
                      initial=base,final=sample)
        if complete:
            result["ttft_ms"]=percentiles([(r["chunks"][0][0]-r["sent"])*1000 for r in complete])
            result["wall_ms"]=percentiles([(r["end"]-r["sent"])*1000 for r in complete])
        json.dump(dict(summary=result,requests=entries,samples=samples),log,allow_nan=False)
    print(json.dumps(result),flush=True)
    if len(complete)!=7*bursts or result["counts"].get("disconnected")!=bursts:
        raise RuntimeError("unexpected request results, see "+str(path))
    if base!=sample or any(sample.values()):
        raise RuntimeError("service did not return to idle")
