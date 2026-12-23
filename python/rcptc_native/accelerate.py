"""Optional HIP fusions and single-row routed MoE subgraphs. No serving defaults."""
from contextvars import ContextVar
import torch
from .weights import invoke, library

fused = ContextVar('fused', default=False)


def rotate(x, sign, post=False):
    if x.numel()%256 or sign.numel()!=256:
        raise ValueError('expected FWHT256 groups and 256 signs')
    data=x.float().contiguous()
    out=torch.empty_like(data)
    invoke(library().rcptc_rotate256,[data,sign.float().contiguous(),out],x.numel()//256,int(post))
    return out


def causal4(data,w,n,stride):
    if stride not in (1,3) or data.shape!=(n+3*stride,8192) or w.shape!=(8192,1,4):
        raise ValueError('expected four-tap 8192-channel convolution')
    x=data.float().contiguous()
    out=x.new_empty((n,8192))
    invoke(library().rcptc_causal4,[x,w.float().contiguous(),out],n,stride)
    return out


class MoEGraphs:
    """Capture on the second occurrence. Exclude data-dependent protected rows."""
    def __init__(self,model):
        if model.tp!=1:
            raise ValueError('single-rank capture only')
        self.model=model
        self.entries={}
        self.captured=self.replayed=self.eager=0

    def run(self,index,x,w,shards):
        from .numerics import uniform
        if x.shape!=(1,2048) or shards[0].protected:
            self.eager+=1
            return self.model.moe(x,w,shards)
        key=(index,x.device,x.dtype,uniform.get(),id(shards[0]))
        stream=torch.cuda.current_stream(x.device)
        if key not in self.entries:
            self.eager+=1
            result=self.model.moe(x,w,shards)
            self.entries[key]=None
            return result
        if self.entries[key] is None:
            buf=x.clone()
            graph=torch.cuda.CUDAGraph()
            # The capture stream waits for all caller writes. CUDA Graphs on
            # PyTorch ROCm dispatch to HIP graph capture and replay.
            capture=torch.cuda.Stream(device=x.device)
            capture.wait_stream(stream)
            with torch.cuda.graph(graph,stream=capture):
                output=self.model.moe(buf,w,shards)
            self.entries[key]=(graph,buf,output,stream.cuda_stream)
            self.captured+=1
        graph,buf,output,owner=self.entries[key]
        if stream.cuda_stream!=owner:
            self.eager+=1
            return self.model.moe(x,w,shards)
        buf.copy_(x)
        graph.replay()
        self.replayed+=1
        return output.clone()
