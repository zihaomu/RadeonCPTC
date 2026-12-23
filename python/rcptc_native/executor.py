"""TP1 C++ generation. Python prepares the tensor bank once, outside the token loop."""
from pathlib import Path
import os
import torch


class Executor:
    def __init__(self, model, library=None):
        if model.tp!=1 or model.kv!='i4r' or model.draft or model.lookahead:
            raise ValueError('C++ generator requires TP1, i4r, no draft and no lookahead')
        if library is None:
            library = Path(os.environ['RCPTC_HIP_LIB']).with_name('librcptc_executor.so')
        torch.ops.load_library(str(library))
        self.model = model  # Keep the mapped PLE table alive.
        self.bank = {k:getattr(model, k) for k in ('embed','sign','lm_head','table','mult','offset','vocab')}
        self.bank['ple_scale'] = torch.tensor(model.ple_scale, dtype=torch.float32)
        self.bank.update(model.final)
        for i, (weights, (part,)) in enumerate(model.layers):
            row = dict(weights)
            for name, items in zip(('gu','down'),part.banks,strict=True):
                row.update({name+str(j):t for j,t in enumerate(items)})
            for e, (gu, down) in part.protected.items():
                row['p'+str(e)] = gu
                row['d'+str(e)] = down
            self.bank.update({f'{i}.{k}':v for k,v in row.items()})

    @torch.inference_mode()
    def generate(self, tokens, limit, chunk=2048):
        ids, logits = torch.ops.rcptc_native.generate(self.bank, torch.tensor(tokens, dtype=torch.long),
                                                       limit, chunk)
        return ids.tolist(), logits

    kv='i4r'

    @torch.inference_mode()
    def batch(self,work):
        states=[]
        positions=[]
        inputs=[]
        heads=[]
        for previous,tokens,head in work:
            if type(head) is not bool or any(type(t) is not int for t in tokens):
                raise ValueError('expected integer tokens and a boolean head selector')
            if any(k in previous for k in ('dflash','carry','draft','verify')):
                raise ValueError('speculative history cannot enter the C++ batch')
            flat={}
            for i in range(40):
                for k,t in previous.get(i,{}).items():
                    if k=='tokens':
                        t=torch.tensor(t,dtype=torch.long)
                    elif k in ('keys','kv'):
                        t=t[0] if len(t)==1 else torch.cat(t)
                    flat[f'{i}.{k}']=t
            states.append(flat)
            inputs.append(torch.tensor(tokens,dtype=torch.long))
            heads.append(int(head))
            positions.append(previous.get('length',0))
        outputs=torch.ops.rcptc_native.batch(self.bank,inputs,states,positions,heads)
        self.model.sync()
        result=[]
        for pos,ids,output in zip(positions,inputs,outputs,strict=True):
            state={'length':pos+len(ids)}
            for key,value in output.items():
                if key=='logits':
                    state[key]=value
                    continue
                i,k=key.split('.',1)
                if k=='tokens':
                    value=tuple(value.tolist())
                elif k in ('keys','kv'):
                    value=(value,)
                state.setdefault(int(i),{})[k]=value
            result.append(state)
        return result

    def step(self,previous,tokens,*,logits=True):
        return self.batch([(previous,tokens,logits)])[0]
