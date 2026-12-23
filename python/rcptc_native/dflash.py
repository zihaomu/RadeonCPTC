"""Independent Qwen4 DFlash2 BF16 reference and two-path verification.

The draft cache belongs to a single committed cursor. The target alone decides
tokens. A rejected suffix never contributes context to the next proposal.
"""
from dataclasses import replace
import json
from pathlib import Path
import torch
import torch.nn.functional as F
from safetensors.torch import load_file
from .model import EOS
from .numerics import uniform


def rms(x,w):
    z=x.float()
    return (z*torch.rsqrt(z.square().mean(-1,keepdim=True)+1.e-6)*w.float()).bfloat16()


def rotate(x,positions):
    angle=positions[:,None,None]*(1.e7**(-torch.arange(64,device=x.device)/64))
    a,b=x.float().chunk(2,-1)
    c,s=angle.cos(),angle.sin()
    return torch.cat((a*c-b*s,b*c+a*s),-1).bfloat16()


def conv(x,coef,base):
    coeff=base.float()+coef.float().repeat_interleave(16,dim=-1)
    z=coeff[:,0]*x.float()
    z[1:]+=coeff[1:,1]*x[:-1].float()
    return z.bfloat16()


class DFlash2:
    def __init__(self,model,directory):
        root=Path(directory)
        cfg=json.loads((root/'config.json').read_text())
        d=cfg['dflash_config']
        if (cfg['num_hidden_layers']!=5 or cfg['hidden_size']!=2048 or
                d['target_layer_ids']!=[19,23,27,31,35] or d['mask_token_id']!=248077 or
                cfg['sliding_window']!=2048 or not cfg['is_causal'] or
                cfg['rope_theta']!=10000000 or cfg['partial_rotary_factor']!=1 or
                d['conv_group_size']!=16 or d['selector_rank']!=256 or d['block_size']!=8):
            raise ValueError('expected RadixArk Qwen4-35B-A3B DFlash2')
        if model.draft is not None or model.tp!=1 or not uniform.get():
            raise ValueError('use a uniform TP1 target without MTP')
        self.model=model
        self.device=model.devices[0]
        self.taps=tuple(i+1 for i in d['target_layer_ids'])
        self.w=load_file(root/'model.safetensors',device=str(self.device))
        self.layers=[{k.removeprefix(f'layers.{i}.'):v for k,v in self.w.items()
                      if k.startswith(f'layers.{i}.')} for i in range(5)]

    @staticmethod
    def kv(x,w,pos):
        k=F.linear(x,w['self_attn.k_proj.weight']).view(-1,2,128)
        k=rotate(rms(k,w['self_attn.k_norm.weight']),pos)
        v=F.linear(x,w['self_attn.v_proj.weight']).view(-1,2,128)
        return torch.stack((k,v),dim=1)

    def advance(self,prev,result,taps):
        if prev.get('length',0) and 'dflash' not in prev:
            raise ValueError('DFlash2 requires its own matched prefix')
        # Only the sliding window can affect subsequent draft blocks.
        x=F.linear(torch.cat(taps,1)[-2048:],self.w['fc.weight'])
        x=rms(x,self.w['hidden_norm.weight'])
        end=result['length']
        pos=torch.arange(end-len(x),end,device=self.device)
        states=[]
        for i,w in enumerate(self.layers):
            kv=self.kv(x,w,pos)
            if 'dflash' in prev:
                kv=torch.cat((prev['dflash'][i],kv))[-2048:].clone()
            states.append(kv)
        result['dflash']=tuple(states)

    def attention(self,x,w,pos,context):
        q=F.linear(x,w['self_attn.q_proj.weight']).view(-1,16,128)
        q=rotate(rms(q,w['self_attn.q_norm.weight']),pos)
        k,v=torch.cat((context,self.kv(x,w,pos))).unbind(1)
        # Query i sees the committed history, the anchor and rows through i.
        at=torch.arange(len(k),device=self.device)[None,:]
        end=len(context)+torch.arange(len(x),device=self.device)[:,None]
        valid=(at<=end)&(at>end-2048)
        q=q.view(len(x),2,8,128)
        scores=torch.einsum('thrd,shd->thrs',q,k).float()*(128**-0.5)
        probs=scores.masked_fill(~valid[:,None,None,:],-torch.inf).softmax(-1)
        out=torch.einsum('thrs,shd->thrd',probs.bfloat16(),v)
        return F.linear(out.reshape(len(x),2048),w['self_attn.o_proj.weight'])

    @torch.inference_mode()
    def propose(self,frame,depth=7,tree=False):
        if not 1<=depth<=7 or frame.pending is None or frame.stop:
            raise ValueError('expected 1 to 7 drafts and a live anchor')
        seq=[frame.pending]+[248077]*depth
        pos=torch.arange(len(seq),device=self.device)+len(frame.history)
        x=self.model.embed[torch.tensor(seq,device=self.device)]
        for i,w in enumerate(self.layers):
            for stage,norm in (('attention','input'),('mlp','post_attention')):
                h=rms(x,w[norm+'_layernorm.weight'])
                coef=F.linear(h,w[stage+'_conv.kernel_projection.weight']).view(-1,2,2,128)
                base=w[stage+'_conv.base_kernel']
                h=conv(h,coef[:,0],base[0])
                if stage=='attention':
                    h=self.attention(h,w,pos,frame.state['dflash'][i])
                else:
                    h=F.linear(F.silu(F.linear(h,w['mlp.gate_proj.weight']))*
                               F.linear(h,w['mlp.up_proj.weight']),w['mlp.down_proj.weight'])
                x=x+conv(h,coef[:,1],base[1])
        x=rms(x[1:],self.w['norm.weight'])
        unary,candidates=F.linear(x,self.model.lm_head).float().topk(16,dim=1)
        stem='candidate_selector.'
        proj=F.linear(x,self.w[stem+'hidden_projection.weight']).float()
        pred=self.w[stem+'predecessor_codebook']
        succ=self.w[stem+'successor_codebook'][candidates].float()
        def walk(fork=-1):
            last=frame.pending
            path=[]
            for j in range(depth):
                scores=unary[j]+(succ[j]*(proj[j]*pred[last].float())).sum(1)
                last=int(candidates[j,scores.topk(2).indices[int(j==fork)]])
                path.append(last)
                if last in EOS:
                    break
            return path
        return [walk(),walk(0)] if tree else [walk()]


def verify_paths(model,frame,paths):
    """Batch sibling paths, then commit the longest matching prefix exactly once."""
    if (frame.pending is None or frame.stop or not uniform.get() or not 1<=len(paths)<=2 or
            any(not 1<=len(path)<=7 for path in paths)):
        raise ValueError('invalid verification block')
    # At most four rows per verifier call, including siblings. Stop evaluating
    # a sibling as soon as it disagrees with the target. Keep completed tiles
    # immutable so rejection only needs to replay the last partial tile.
    inputs=[[frame.pending,*path] for path in paths]
    states=[frame.state]*len(paths)
    active=list(range(len(paths)))
    start=0
    while active:
        width=4//len(active)
        jobs=[(states[i],inputs[i][start:start+width],'all') for i in active]
        trials=model.batch(jobs)
        keep=[]
        finished=[]
        for i,trial,(_,tokens,_) in zip(active,trials,jobs,strict=True):
            choices=trial.pop('verify')
            if len(choices)!=len(tokens):
                raise RuntimeError('verifier row count mismatch')
            for offset,token in enumerate(choices):
                j=start+offset
                matched=j<len(paths[i]) and paths[i][j]==token
                if not matched or token in EOS:
                    finished.append((j+int(matched),i,token,offset+1,trial,tokens))
                    break
            else:
                states[i]=trial
                keep.append(i)
        if keep:
            active=keep
            start+=width
            continue
        accepted,winner,last,used,trial,tokens=max(finished,key=lambda item:item[0])
        if used!=len(tokens):
            trial=model.step(states[winner],tokens[:used])
        emitted=paths[winner][:start+used-1]+[last]
        consumed=inputs[winner][:len(emitted)]
        return (replace(frame,state=trial,history=frame.history+tuple(consumed),pending=last,
                        emitted=frame.emitted+len(emitted),stop='eos' if last in EOS else ''),
                emitted,accepted,winner)
    raise RuntimeError('incomplete verifier result')
