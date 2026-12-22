"""Collect and compare full-vocabulary KLD records for the Qwen4 holdout."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import subprocess
import tempfile


def check(flag,message):
    if not flag:
        raise ValueError(message)


def record(prefix,model,corpus,out):
    import yaml
    check(corpus.is_file() and model.is_file(),"missing corpus or model")
    config = dict(server={"radiance-home":str((prefix/"share/radeoncptc").resolve()),
                          "kernels":"libr4d:libavx:libref"},
                  memory={"gpu-headroom-mib":512},
                  models={"qwen4":{
                      "model":str(model.resolve()),"tp":2,"kv-cache-dtype":"bf16",
                      "max-num-seqs":1,"max-model-len":4096,"max-num-batched-tokens":512,
                      "num-speculative-tokens":0,"no-prefix-cache":True,
                      "ngram-placement":"ram","placement":"expert_tiered",
                      "host-pool-mib":32768,"mm-max-patches":0,"tp-wire":"wht6",
                      "kld-corpus":str(corpus.resolve()),"kld-record":str(out.resolve())}})
    if out.exists():
        raise FileExistsError(out)
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp)/"record.yaml"
        path.write_text(yaml.safe_dump(config,sort_keys=False))
        subprocess.run([prefix/"bin/rc-engine","--config",path],check=True)
    check((out/"kld.json").is_file(),"missing KLD output")


def metadata(root,teacher,*,documents=32):
    spec=json.loads((root/"kld.json").read_text())
    check(spec["format"]=="radiance-kld-1" and spec["top"]==16,"unsupported KLD format")
    n,v=teacher["positions"],teacher["vocab"]
    check((n,v)==(spec["rows"],spec["n_vocab"]),"record size mismatch")
    check(n==documents*256 and len(spec["docs"])==documents and
          [d["source"] for d in spec["docs"]]==teacher["documents"],"document mismatch")
    for i,d in enumerate(spec["docs"]):
        check((d["tokens"],d["score_from"],d["row0"])==(257,0,256*i),"target shift")
    for name,size in [("tokens.i32",documents*257*4),("rows.f32",8*n),
                      ("top.bin",16*8*n),("logp.f16",2*n*v)]:
        check((root/name).stat().st_size==size,"wrong size for "+name)
    digest=hashlib.sha256((root/"tokens.i32").read_bytes()).hexdigest()
    check(digest==teacher["token_hash"],"holdout token hash mismatch")


def score(root,teacher,oracle):
    import numpy as np
    import torch
    metadata(root,teacher)
    n,v=oracle.shape
    ids=np.fromfile(root/"tokens.i32","<i4").reshape(32,257)[:,1:].ravel()
    q=np.memmap(root/"logp.f16",dtype="<f2",mode="r",shape=(n,v))
    top=np.fromfile(root/"top.bin",dtype=[("id","<i4"),("lp","<f4")]).reshape(n,16)
    nll=np.fromfile(root/"rows.f32","<f4").reshape(n,2)[:,0]
    check(np.isfinite(nll).all() and (nll>=0).all(),"invalid target log probability")
    check(ids.min()>=0 and ids.max()<v and top["id"].min()>=0 and top["id"].max()<v,
          "invalid token ID")
    check((np.diff(np.sort(top["id"],axis=1),axis=1)>0).all(),"duplicate top IDs")
    check(np.isfinite(top["lp"]).all() and (np.diff(top["lp"],axis=1)<=0).all(),
          "invalid top probabilities")
    chunks=[]
    for start in range(0,n,32):
        sl=slice(start,start+32)
        p=torch.from_numpy(oracle[sl].copy())
        estimate=torch.from_numpy(q[sl].astype(np.float32))
        estimate.scatter_(1,torch.from_numpy(top[sl]["id"].astype(np.int64)),
                          torch.from_numpy(top[sl]["lp"].copy()))
        kl=((p-estimate.log_softmax(1))*p.exp()).sum(1)
        check(torch.isfinite(kl).all() and kl.min()>-1e-4,"invalid KL")
        agree=p.argmax(1)==torch.from_numpy(top[sl,0]["id"].copy())
        ref=-p[torch.arange(len(p)),torch.from_numpy(ids[sl].astype(np.int64))]
        chunks.append(torch.stack([kl,agree.float(),ref],dim=1).numpy())
    values=np.concatenate(chunks)
    return dict(kl=values[:,0],top1=values[:,1],nll=nll,bf16_nll=values[:,2])


def summary(data):
    values={k:float(v.mean()) for k,v in data.items()}
    values["ppl"]=math.exp(values["nll"])
    return values


def paired(a,b,draws):
    import numpy as np
    out={}
    for key in ("kl","top1","nll"):
        baseline,trial=(arm[key].reshape(32,256).mean(axis=1)[draws].mean(axis=1) for arm in (a,b))
        if key=="kl":
            check((baseline>0).all(),"zero KL denominator")
            result=trial/baseline
        else:
            result=trial-baseline
        out[key]=np.quantile(result,[.025,.975]).tolist()
    return out


def compare(teacher_dir,folders):
    import numpy as np
    import torch
    torch.set_num_threads(10)
    teacher=json.loads((teacher_dir/"teacher.json").read_text())
    n,v=teacher["positions"],teacher["vocab"]
    path=teacher_dir/"teacher.f32"
    check(path.stat().st_size==teacher["size"]==n*v*4,"wrong BF16 teacher size")
    oracle=np.memmap(path,dtype="<f4",mode="r",shape=(n,v))
    groups=np.array([name.split("-")[0] for name in teacher["documents"]])
    strata={k:np.flatnonzero(groups==k) for k in sorted(set(groups))}
    check(len(strata)==4 and all(len(g)==8 for g in strata.values()),"unbalanced corpus")
    rng=np.random.default_rng(20261222)
    draws=np.hstack([rng.choice(g,(5000,len(g))) for g in strata.values()])
    arms={k:score(p,teacher,oracle) for k,p in folders.items()}
    details={}
    for name,data in arms.items():
        by_family={k:summary({metric:x.reshape(32,256)[indices] for metric,x in data.items()})
                   for k,indices in strata.items()}
        details[name]=dict(overall=summary(data),families=by_family)
    return dict(positions=n,vocab=v,token_hash=teacher["token_hash"],arms=details,
                intervals={k:paired(a,arms["candidate"],draws)
                           for k,a in arms.items() if k!="candidate"})


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    sub=parser.add_subparsers(dest="command",required=True)
    capture=sub.add_parser("record")
    for key in ("prefix","model","corpus","output"):
        capture.add_argument(key,type=Path)
    audit=sub.add_parser("score")
    for key in ("teacher","iqr","candidate"):
        audit.add_argument(key,type=Path)
    audit.add_argument("--assembled",type=Path)
    args=parser.parse_args()
    if args.command=="record":
        record(args.prefix,args.model,args.corpus,args.output)
    else:
        folders={"iqr":args.iqr,"candidate":args.candidate}
        if args.assembled:
            folders["assembled"]=args.assembled
        print(json.dumps(compare(args.teacher,folders),indent=2,allow_nan=False))
