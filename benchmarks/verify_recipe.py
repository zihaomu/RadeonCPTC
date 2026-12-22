"""Verify expert selection and bit-exact BF16 preservation in a checkpoint_diff inventory."""
import argparse
from collections import Counter
import json
from pathlib import Path
import re

from checkpoint_diff import digest_range
from checkpoint import read, require, source

CAST = re.compile(r"blk\.(\d+)\.ffn_\*_exps\.(\d+)\.weight\s+cast\s+dtype=bf16")
SHAPES = {"gate_up":[1024,2048],"down":[2048,512]}


def protected_pairs(text):
    pairs=set()
    for line in text.splitlines():
        rule=line.split("#",1)[0].strip()
        match=CAST.fullmatch(rule)
        if match:
            layer,expert=map(int,match.groups())
            require(layer<40 and expert<256 and (layer,expert) not in pairs,
                    "invalid protected expert")
            pairs.add((layer,expert))
    require(len(pairs)==10,"expected ten protected experts")
    return pairs


def original_plane(root,index,layer,kind,expert):
    key=f"model.language_model.layers.{layer}.mlp.experts.{kind}_proj"
    path=(root/index[key]).resolve()
    require(path.parent==root.resolve(),"bad shard path")
    with path.open("rb") as stream:
        length=int.from_bytes(read(stream,0,8),"little")
        record=json.loads(read(stream,8,length))[key]
        shape=SHAPES[kind]
        size=2*shape[0]*shape[1]
        start,end=record["data_offsets"]
        require(record["dtype"]=="BF16" and record["shape"]==[256,*shape] and
                start>=0 and end-start==256*size and end+8+length<=path.stat().st_size,
                "wrong source bank for "+key)
        return [size,digest_range(stream,8+length+start+expert*size,size)]


def verify(root,recipe,snapshot):
    source(root)
    idx=json.loads((root/"model.safetensors.index.json").read_bytes())["weight_map"]
    keep=protected_pairs(recipe.read_text())
    counts=Counter()
    for layer in range(41):
        for expert in range(256):
            for kind,shape in SHAPES.items():
                name=f"blk.{layer}.ffn_{kind}_exps.{expert}.weight"
                item=snapshot["tensors"][name]
                require(item["shape"]==shape,"unexpected shape for "+name)
                if (layer,expert) in keep:
                    scheme="plain"
                    require(item["parts"]==[original_plane(root,idx,layer,kind,expert)],
                            "BF16 plane changed for "+name)
                elif layer==40:
                    scheme="affine"
                else:
                    scheme="trellis" if kind=="gate_up" else "cptc16q5"
                require(item["scheme"]==scheme,"wrong encoding for "+name)
                counts[scheme+"_"+kind]+=1
    return dict(protected_experts=len(keep),bit_identical_bf16_planes=2*len(keep),
                checked_expert_tensors=sum(counts.values()),counts=counts)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ("bf16","recipe","inventory"):
        parser.add_argument(name,type=Path)
    args=parser.parse_args()
    print(json.dumps(verify(args.bf16,args.recipe,json.loads(args.inventory.read_bytes())),indent=2))
