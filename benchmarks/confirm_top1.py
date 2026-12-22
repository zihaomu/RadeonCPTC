"""Independent, balanced Top-1 comparison at 32,768 held-out positions."""
import argparse
import hashlib
import json
from pathlib import Path
import random
import sys

from teacher import check, metadata

COUNT = 32
FAMILIES = ("zh", "en", "math", "code")
SEED = 20261223
EXCLUDED = {"lq_gptq.cpp", "lq_grid.cpp", "engine.cpp", "engine_kld.cpp",
            "rad_encoding.h", "config.cpp", "rad_convert.cpp", "r4d_moe_iqr.hip"}


def digest(data):
    return hashlib.sha256(data).hexdigest()


def save(p, data):
    with p.open("x") as f:
        json.dump(data, f, indent=2, ensure_ascii=False, allow_nan=False)
        f.write("\n")


def synthetic(i):
    rng = random.Random(SEED + i)
    zh, math = [], []
    for j in range(12):
        a,b,c,d = (rng.randrange(10,90) for _ in range(4))
        zh.append(f"{j+1}月，第{i+11}组清点仓库。东区存放了{a}件材料，西区存放了{b}件，"
                  f"两区合计{a+b}件。从西区调出{min(b,c)}件以后，另一批{d}件货物将于月底送达。"
                  "请核对调拨记录，按场地列出各区的月末库存。")
        math.append(f"Question {j+1}. Let a = {a}, b = {b}, c = {c}. Calculate a(b+c) - b(c-{d}). "
                    f"First sum b+c = {b+c}. Then a(b+c) = {a*(b+c)}, b(c-{d}) = {b*(c-d)}. "
                    f"The difference is {a*(b+c)-b*(c-d)}. Expanding gives ab + ac - bc + {d}b.")
    return "\n".join(zh), "\n".join(math)


def freeze(args):
    import numpy as np
    import pyarrow.parquet as pq
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(args.checkpoint/"tokenizer-compat", local_files_only=True)
    docs = pq.read_table(args.test, columns=["messages"]).to_pylist()
    text = ["\n".join(m["content"] for m in doc["messages"]) for doc in docs]
    english = [s for s in text if len(s)>2000 and s.isascii()][8:]
    code = [p for p in sorted((args.source/"core").rglob("*.cpp"))
            if p.name not in EXCLUDED and p.stat().st_size >= 6000]
    random.Random(SEED).shuffle(code)
    prior = json.loads(args.previous.read_text())
    cal = json.loads(args.calibration.read_text())
    check(len(prior)==32 and len(cal)==32, "unexpected prior corpus or calibration")
    seen = {tuple(row[:256]) for row in [*prior.values(), *cal]}
    ids, rows = {}, []
    def encode(s):
        return tok.encode(s,add_special_tokens=False)
    def add(key, sample):
        raw = encode(sample)
        for start in range(50):
            chunk = raw[start:start+257]
            if len(chunk)!=257 or tuple(chunk[:256]) in seen:
                continue
            prompt = tok.decode(chunk,skip_special_tokens=False)
            if "\ufffd" not in prompt and encode(prompt)==chunk:
                seen.add(tuple(chunk[:256]))
                ids[key] = chunk
                rows.append(dict(source=key,prompt=prompt))
                return True
        return False
    eng, source = iter(english), iter(code)
    for i in range(COUNT):
        zh, math = synthetic(i)
        check(add(f"zh-{i}",zh) and add(f"math-{i}",math), "synthetic corpus mismatch")
        check(any(add(f"en-{i}",s) for s in eng), "not enough held-out English examples")
        check(any(add(f"code-{i}",p.read_text()[1500:6500]) for p in source), "not enough code")
    args.root.mkdir()
    corpus = "".join(json.dumps(row,ensure_ascii=False)+"\n" for row in rows)
    (args.root/"corpus.jsonl").write_text(corpus)
    save(args.root/"ids.json",ids)
    save(args.root/"manifest.json",dict(documents=list(ids),positions=len(ids)*256,
         corpus_sha256=digest(corpus.encode()),token_hash=digest(np.asarray(list(ids.values()),"<i4").tobytes()),
         seed=SEED, test_sha256=digest(args.test.read_bytes())))


def frozen(root):
    import numpy as np
    spec = json.loads((root/"manifest.json").read_text())
    ids = json.loads((root/"ids.json").read_text())
    expected = {f"{family}-{i}" for family in FAMILIES for i in range(COUNT)}
    check(set(ids)==expected and list(ids)==spec["documents"] and spec["seed"]==SEED,
          "unexpected strata or ordering")
    tokens = np.asarray(list(ids.values()),"<i4")
    check(tokens.shape==(128,257) and spec["positions"]==32768, "wrong corpus size")
    check(digest(tokens.tobytes())==spec["token_hash"] and
          digest((root/"corpus.jsonl").read_bytes())==spec["corpus_sha256"],"corpus changed")
    return spec, tokens.tolist()


def reference(args):
    import torch
    import numpy as np
    sys.path.insert(0,str(args.prefix/"share/radeoncptc"))
    import calibrate as ref
    spec, ids = frozen(args.root)
    torch.set_num_threads(12)
    with torch.inference_mode():
        model = ref.Qwen4MoeForConditionalGeneration.from_pretrained(
            args.checkpoint,dtype=torch.bfloat16,local_files_only=True,
            attn_implementation="eager",experts_implementation="eager")
        model.eval()
        trunk = model.model.language_model
        draft, mt = ref.load_draft(args.checkpoint,trunk)
        outputs = []
        def capture(module,inputs,output):
            outputs.append(output.detach().cpu())
        handle = trunk.layers[-1].register_forward_hook(capture)
        ref.collect_on_gpu(trunk,draft,mt,ids,2)
        handle.remove()
        check(len(outputs)==len(ids)//2,"missing batches")
        mix = trunk.hyper_connection_mixer.cuda()
        head = model.lm_head.cuda()
        best = []
        for batch in outputs:
            for row in mix(batch.cuda()):
                logits = head(row[:-1]).float().log_softmax(-1)
                check(logits.isfinite().all(),"nonfinite BF16 reference")
                best.append(logits.argmax(-1).cpu().numpy())
        data = np.asarray(best,"<i4")
        check(data.shape==(128,256),"reference shape mismatch")
        with (args.root/"top1.i32").open("xb") as f:
            f.write(data.tobytes())
        save(args.root/"reference.json",dict(token_hash=spec["token_hash"],
             top1_sha256=digest(data.tobytes()),vocab=logits.shape[1]))


def score(args):
    import numpy as np
    spec, _ = frozen(args.root)
    ref = json.loads((args.root/"reference.json").read_text())
    raw = (args.root/"top1.i32").read_bytes()
    check(ref["token_hash"]==spec["token_hash"] and digest(raw)==ref["top1_sha256"],
          "reference mismatch")
    oracle = np.frombuffer(raw,"<i4")
    v = ref["vocab"]
    check(oracle.shape==(32768,) and oracle.min()>=0 and oracle.max()<v,"bad reference")
    groups = np.array([s.split("-")[0] for s in spec["documents"]])
    rng = np.random.default_rng(SEED)
    draws = np.hstack([rng.choice(np.flatnonzero(groups==k),(5000,COUNT)) for k in sorted(FAMILIES)])
    rate = {}
    for name,path in (("iqr",args.iqr),("candidate",args.candidate)):
        metadata(path,dict(spec,vocab=v),documents=128)
        rank = np.fromfile(path/"top.bin",dtype=[("id","<i4"),("lp","<f4")]).reshape(-1,16)
        check(np.isfinite(rank["lp"]).all() and (np.diff(rank["lp"],axis=1)<=0).all(),
              "invalid top probabilities")
        check(rank["id"].min()>=0 and rank["id"].max()<v and
              (np.diff(np.sort(rank["id"],axis=1),axis=1)>0).all(),"invalid ID or duplicate")
        rate[name] = (rank[:,0]["id"]==oracle).reshape(-1,256).mean(1)
    delta = rate["candidate"] - rate["iqr"]
    ci = np.quantile(delta[draws].mean(1),[.025,.975]).tolist()
    summary = dict(documents=len(groups),positions=spec["positions"],seed=SEED,
                   token_hash=spec["token_hash"],corpus_sha256=spec["corpus_sha256"],
                   test_sha256=spec["test_sha256"],top1_sha256=ref["top1_sha256"],
                   arms={k:dict(overall=a.mean(),by_family={g:a[groups==g].mean() for g in FAMILIES})
                         for k,a in rate.items()},
                   difference=delta.mean(),interval=ci,lower_limit=-.005,within_budget=ci[0]>=-.005,
                   paired_counts=[dict(family=family,iqr=int(a*256),candidate=int(b*256))
                                  for family,a,b in zip(groups,rate["iqr"],rate["candidate"])])
    print(json.dumps(summary,indent=2,allow_nan=False))


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    sub = cli.add_subparsers(dest="command",required=True)
    for action,fields in (("freeze",("checkpoint","test","source","previous","calibration")),
                          ("reference",("checkpoint","prefix")),("score",("iqr","candidate"))):
        parser = sub.add_parser(action)
        parser.add_argument("root",type=Path)
        for opt in fields:
            parser.add_argument("--"+opt,type=Path,required=True)
    args = cli.parse_args()
    {"freeze":freeze,"reference":reference,"score":score}[args.command](args)
