"""TP1 and TP2 C++ generation. Python prepares the tensor bank once, outside the token loop."""
from pathlib import Path
import os
import torch
from .numerics import ordered_qsa, bf16_index


class Executor:
    def __init__(self, model, library=None, *, fused=False, graphs=False,
                 attention_graphs=False, coalesce=False):
        if model.kv!='i4r' or model.draft or model.dflash or model.lookahead:
            raise ValueError('C++ generator requires i4r, no draft and no lookahead')
        self.ordered=ordered_qsa.get()
        self.bf16_index=bf16_index.get()
        if self.bf16_index and not self.ordered:
            raise ValueError('BF16 index requires ordered QSA')
        if model.tp==2 and (model.group.layout!='output' or model.group.path!='peer'
                            or not self.ordered or graphs):
            raise ValueError('C++ TP2 requires peer output partition and ordered QSA without MoE graphs')
        if coalesce and model.tp!=2:
            raise ValueError('coalescing requires two GPUs')
        if library is None:
            library = Path(os.environ['RCPTC_HIP_LIB']).with_name('librcptc_executor.so')
        torch.ops.load_library(str(library))
        self.model = model  # Keep the mapped PLE table alive.
        self.bank = {k:getattr(model, k) for k in ('embed','sign','lm_head','table','mult','offset','vocab')}
        self.bank['ple_scale'] = torch.tensor(model.ple_scale, dtype=torch.float32)
        self.bank.update(model.final)
        for i, (weights, shards) in enumerate(model.layers):
            row = dict(weights)
            for rank,part in enumerate(shards):
                prefix='peer.' if rank else ''
                for name, items in zip(('gu','down'),part.banks,strict=True):
                    row.update({prefix+name+str(j):t for j,t in enumerate(items)})
            for e, (gu, down) in shards[0].protected.items():
                row['p'+str(e)] = gu
                row['d'+str(e)] = down
            self.bank.update({f'{i}.{k}':v for k,v in row.items()})

        self.runner=torch.classes.rcptc_native.Runner(self.bank,self.ordered,fused,graphs)
        if self.bf16_index:
            self.runner.enable_bf16_index()
        if attention_graphs or coalesce:
            self.runner.configure(attention_graphs,coalesce)

    def stats(self):
        keys=('graphs','replays','prefill_us','decode_us','peer_qsa_tiles','peer_gdn','peer_moe',
              'capture_us','direct_moe','paired_qsa_tiles')
        values=self.runner.stats()
        if len(values)>len(keys):
            keys+=('qsa_graphs','qsa_replays','gdn_graphs','gdn_replays','attention_capture_us',
                   'qsa_copies','gdn_copies','moe_copies','peer_bytes')
        return dict(zip(keys,values,strict=True))

    @torch.inference_mode()
    def generate(self, tokens, limit, chunk=2048, *, trace=False):
        if trace and limit>256:
            raise ValueError('full logit traces are limited to 256 steps')
        ids, logits=self.runner.run(torch.tensor(tokens,dtype=torch.long),limit,chunk,trace)
        return ids.tolist(), logits

    kv='i4r'

    @torch.inference_mode()
    def batch(self,work):
        states=[]
        positions=[]
        inputs=[]
        heads=[]
        for previous,tokens,head in work:
            if previous and (previous.get('tp_layout','input')!=self.model.group.layout or
                             previous.get('ordered_qsa',False)!=self.ordered or
                             previous.get('bf16_index',False)!=self.bf16_index):
                raise ValueError('incompatible attention or sharding history')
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
        outputs=self.runner.batch(inputs,states,positions,heads)
        self.model.sync()
        result=[]
        for pos,ids,output in zip(positions,inputs,outputs,strict=True):
            state={'length':pos+len(ids)}
            if self.model.tp==2:
                state['tp_layout']='output'
            if self.ordered:
                state['ordered_qsa']=True
            if self.bf16_index:
                state['bf16_index']=True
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
