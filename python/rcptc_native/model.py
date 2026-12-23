"""Qwen4-35B-A3B text trunk. Experimental eager ROCm executor."""
import torch
from .numerics import linear, uniform, ordered_qsa, bf16_index
import torch.nn.functional as F
from .weights import Weights, Experts, invoke
from .attention import norm, signs, attention
from .parallel import ExpertGroup
from .accelerate import causal4, fused

EOS = (248044, 248046)
HC = ('hc_norm', 'hc_down', 'hc_up')
FF = ('ffn_gate_inp', 'ffn_gate_shexp', 'ffn_gate_up_shexp', 'ffn_down_shexp')
QSA = ('attn_qg', 'attn_k', 'attn_v', 'attn_k_norm', 'attn_q_norm', 'attn_output',
       'qsa_k_norm', 'qsa_q_norm', 'qsa_qk')
GDN = ('ssm_ab', 'ssm_conv1d', 'ssm_inz', 'ssm_norm', 'ssm_out')
PLE = ('ple_conv', 'ple_key', 'ple_value', 'ple_norm_key', 'ple_norm_query', 'ple_norm_conv')


def read_hc(h, w, prefix):
    # Preserve the row-wise reduction used by greedy decode in short MTP blocks.
    if uniform.get() and 1<len(h)<=4:
        parts = [read_hc(row, w, prefix) for row in h.split(1)]
        if prefix=='output_':
            return torch.cat(parts)
        return tuple(torch.cat(group) for group in zip(*parts))
    z = norm(h, w[prefix+'hc_norm'].view(4, 2048))
    flat = z.flatten(1).bfloat16()
    mix = linear(F.silu(linear(flat, w[prefix+'hc_down'])/4), w[prefix+'hc_up'])
    x = (mix.view_as(z).float().sigmoid()*z).mean(1).bfloat16()
    if prefix == 'output_':
        return x
    inject = 2*((linear(flat, w[prefix+'hc_inject'])).float()/4).sigmoid()
    return x, inject[:, :, None]


def convolution(x, w, state, name, stride):
    history = state.get(name)
    if history is None:
        history = x.new_zeros((3*stride, x.shape[-1]))
    data = torch.cat((history, x))
    state[name] = data[-3*stride:].clone()
    if fused.get():
        return causal4(data,w,len(x),stride)
    return F.silu(sum(data[i*stride:i*stride+len(x)].float()*w[:, 0, i] for i in range(4)))


def delta(x, w, state, lib):
    z = linear(x, w['ssm_inz'])
    a, b = (linear(x, w['ssm_ab'])).float().chunk(2, -1)
    conv = convolution(z[:, :8192], w['ssm_conv1d'], state, 'conv', 1)
    q, k, v = conv.split([2048, 2048, 4096], -1)
    def unit(t):
        t = t.reshape(len(t), 16, 128)
        return (t*torch.rsqrt(t.square().sum(2, keepdim=True)+1.e-6)).flatten(1)
    qk = torch.cat((unit(q)*(128**-0.5), unit(k)), 1)
    d = torch.exp(-w['ssm_a_log'].float().exp()*F.softplus(a+w['ssm_dt.bias']))
    prev = state.get('gdn')
    # Preserve the committed recurrent state until the entire step succeeds.
    current = q.new_zeros((32, 128, 128)) if prev is None else prev.clone()
    o = q.new_empty((len(x), 4096))
    invoke(lib.rcptc_gdn, [qk, v.contiguous(), d, b.sigmoid(), current, o], len(x))
    state['gdn'] = current
    o = o.view(-1, 32, 128)
    o = o*torch.rsqrt(o.square().mean(-1, keepdim=True)+1.e-6)*w['ssm_norm']
    return linear((o.flatten(1)*z[:, 8192:].float().sigmoid()).bfloat16(), w['ssm_out'])


class Qwen4:
    def __init__(self, path, tp=1, kv='i4r', transport='auto', *, lookahead=None, tp_layout='input'):
        if tp not in (1, 2) or kv not in ('bf16', 'i4r'):
            raise ValueError('unsupported Qwen4 configuration')
        if not torch.version.hip or torch.cuda.device_count()<tp:
            raise RuntimeError('ROCm GPU unavailable')
        self.devices = [torch.device('cuda', i) for i in range(tp)]
        for d in self.devices:
            if not torch.cuda.get_device_properties(d).gcnArchName.startswith('gfx1201'):
                raise RuntimeError(f'{d} requires gfx1201')
        self.group = ExpertGroup(self.devices, transport, tp_layout)
        self.kv, self.tp = kv, tp
        self.draft = None
        self.dflash = None
        self.graphs = None
        self.lookahead = lookahead
        self.source = Weights(path)
        dev = self.devices[0]
        self.sign = signs(dev)
        def dense(key):
            return self.source.dense(key, dev)
        self.embed = dense('token_embd.weight')
        self.lm_head = dense('output.weight')
        self.final = {'output_'+k: dense('output_'+k+'.weight') for k in HC}
        self.layers = []
        for i in range(40):
            pre = f'blk.{i}.'
            names = list(FF)+list(QSA if i%4==3 else GDN)
            names.extend(p+k for p in ('attn_', 'ffn_') for k in (*HC, 'hc_inject'))
            if i==1:
                names.extend(PLE)
                _, scheme, _, planes = self.source.read(pre+'ple_ngram.weight')
                if scheme!=b'affine' or planes[0].dtype != torch.float8_e4m3fn:
                    raise ValueError('unsupported PLE table')
                self.table = planes[0].view(torch.uint8).reshape(-1, 128)
                self.ple_scale = planes[1].float().item()
                self.mult, self.vocab, self.offset = [
                    self.source.dense(pre+'ple_'+k, 'cpu') for k in ('mult', 'vocab_sizes', 'offsets')]
            w = {key: dense(pre+key+'.weight') for key in names}
            if i%4!=3:
                for key in ('ssm_a_log', 'ssm_dt.bias'):
                    w[key] = dense(pre+key)
            shards = [Experts(self.source, i, device, r, tp, tp_layout=='output') for r, device in enumerate(self.devices)]
            self.layers.append((w, shards))
        self.sync()

    def sync(self):
        for d in self.devices:
            torch.cuda.synchronize(d)

    def ple(self, h, w, state, tokens):
        # A short verifier block must retain the greedy reduction order and
        # slide both the n-gram cursor and the FP32 convolution history.
        if uniform.get() and 1<len(tokens)<=4:
            return torch.cat([self.ple(h[j:j+1], w, state, [token])
                              for j, token in enumerate(tokens)])
        seq = torch.tensor(state.get('tokens', (EOS[0], EOS[0]))+tuple(tokens), dtype=torch.long)
        state['tokens'] = tuple(seq[-2:].tolist())
        mixed, addresses = 0, []
        cut = torch.zeros(len(tokens), dtype=torch.bool)
        for j in range(3):
            ids = torch.where(cut, EOS[0], seq[2-j:2-j+len(tokens)])
            cut |= ids==EOS[0]
            mixed = mixed ^ (ids*self.mult[j])
            if j:
                sl = slice((j-1)*8, j*8)
                addresses.append(mixed[:, None]%self.vocab[sl]+self.offset[sl])
        rows = self.table[torch.cat(addresses, 1)]
        z = (rows.view(torch.float8_e4m3fn).float()*self.ple_scale).reshape(-1, 2048).bfloat16().to(h.device)
        k = norm((linear(z, w['ple_key'])).view_as(h), w['ple_norm_key'].view(4, -1))
        q = norm(h, w['ple_norm_query'].view(4, -1))
        score = (k*q).sum(2, keepdim=True)*(2048**-0.5)
        gate = (score.sign()*score.abs().clamp_min(1.e-6).sqrt()).sigmoid()
        value = gate*(linear(z, w['ple_value']))[:, None, :]
        gvn = norm(value, w['ple_norm_conv'].view(4, -1)).flatten(1)
        conv = convolution(gvn, w['ple_conv'], state, 'ple', 3)
        return (h+value+conv.view_as(h)).bfloat16()

    def moe(self, x, w, shards):
        logits = (linear(x, w['ffn_gate_inp'])).float()
        if uniform.get():
            ids = logits.argsort(dim=1, descending=True, stable=True)[:, :8].contiguous()
            best = logits.gather(1, ids)
        else:
            best, ids = logits.topk(8, dim=1)
        order = ids.flatten().argsort(stable=True)
        # Fixed histogram size avoids synchronizing on a dynamic bincount length.
        ends = torch.zeros(256, device=x.device, dtype=torch.int32)
        ends.scatter_add_(0, ids.flatten(), torch.ones_like(order, dtype=torch.int32))
        ends = ends.cumsum(0, dtype=torch.int32)
        total = self.group.reduce(x, ids, order, ends, shards)
        routed = total[order.argsort()].view(-1, 8, 2048)
        y = (best.softmax(1)[:, :, None]*routed).sum(1)
        gate, up = (linear(x, w['ffn_gate_up_shexp'])).chunk(2, -1)
        shared = linear(F.silu(gate)*up, w['ffn_down_shexp'])
        return y+shared*(linear(x, w['ffn_gate_shexp'])).float().sigmoid()

    def step(self, previous, tokens, *, logits=True, trace=None):
        return self.batch([(previous, tokens, logits)], trace)[0]

    @torch.inference_mode()
    def batch(self, work, trace=None):
        """Share projections and routing across requests, with private temporal states."""
        forecasts = {}
        try:
            return self._batch(work, trace, forecasts)
        finally:
            for item in forecasts.values():
                item.close()

    def _batch(self, work, trace, forecasts):
        sizes = [len(tokens) for _, tokens, _ in work]
        if not sizes or min(sizes)<1 or sum(sizes)>32768:
            raise ValueError('invalid batch size')
        ids, results = [], []
        if bf16_index.get() and (not ordered_qsa.get() or self.lookahead):
            raise ValueError('BF16 index requires ordered QSA without lookahead')
        for previous, tokens, _ in work:
            if previous and previous.get('tp_layout','input')!=self.group.layout:
                raise ValueError('incompatible expert layout')
            if previous and previous.get('ordered_qsa',False)!=ordered_qsa.get():
                raise ValueError('incompatible QSA reduction')
            if previous and previous.get('bf16_index',False)!=bf16_index.get():
                raise ValueError('incompatible QSA index precision')
            end = previous.get('length', 0)+len(tokens)
            if end>1048576 or not all(type(t) is int and 0<=t<248320 for t in tokens):
                raise ValueError('invalid model input')
            results.append({'length': end})
            if ordered_qsa.get():
                results[-1]['ordered_qsa']=True
            if bf16_index.get():
                results[-1]['bf16_index']=True
            if self.group.layout!='input':
                results[-1]['tp_layout']=self.group.layout
            ids.extend(tokens)
        h = self.embed[torch.tensor(ids, device=self.embed.device)][:, None, :].expand(-1, 4, -1)
        # In the strict oracle keep the reference shapes independent of batch
        # neighbours, including protected BF16 experts. C++ can share the
        # quantized expert dispatch while retaining these per-request shapes.
        isolate = ordered_qsa.get() and len(sizes)>1
        def read(hidden, weights, prefix):
            if not isolate:
                return read_hc(hidden, weights, prefix)
            parts = [read_hc(part, weights, prefix) for part in hidden.split(sizes)]
            return tuple(torch.cat(group) for group in zip(*parts))
        taps = [[] for _ in work] if self.dflash else None
        for i, (w, shards) in enumerate(self.layers):
            states = []
            for (prev, _, _), result in zip(work, results):
                result[i] = prev.get(i, {}).copy()
                states.append(result[i])
            if i==1:
                h = torch.cat([self.ple(chunk, w, st, tokens)
                               for chunk, st, (_, tokens, _) in zip(h.split(sizes), states, work)])
            # At the entrance to trunk layer i, before its attention/recurrence.
            if self.lookahead and i in self.lookahead.sources:
                for row, (chunk, (prev, _, _)) in enumerate(zip(h.split(sizes), work)):
                    item = self.lookahead.predict(i, row, chunk, prev, self.layers, read_hc)
                    if item is not None:
                        forecasts[item.target, row] = item
            x, gate = read(h, w, 'attn_')
            if self.dflash and i in self.dflash.taps:
                for dst, part in zip(taps, x.split(sizes)):
                    dst.append(part)
            rows = []
            for row, (chunk, state, (prev, _, _)) in enumerate(zip(x.split(sizes), states, work)):
                if i%4==3:
                    key = i, row
                    item = forecasts.get(key)
                    y = attention(chunk, w, state, prev.get('length', 0), self.sign, self.kv, item)
                    if item is not None:
                        forecasts.pop(key).close()
                else:
                    y = delta(chunk, w, state, self.source.lib)
                rows.append(y)
            h = (h+gate*torch.cat(rows)[:, None, :]).bfloat16()
            x, gate = read(h, w, 'ffn_')
            if isolate:
                y = torch.cat([self.moe(part, w, shards) for part in x.split(sizes)])
            else:
                y = self.graphs.run(i,x,w,shards) if self.graphs else self.moe(x,w,shards)
            h = (h+gate*y[:, None, :]).bfloat16()
            if trace:
                trace(i, h, y)
        if self.dflash:
            for (previous, _, _), result, captured in zip(work, results, taps):
                self.dflash.advance(previous,result,captured)
        for (previous, tokens, logits), result, chunk in zip(work, results, h.split(sizes)):
            if self.draft is not None:
                self.draft.advance(previous, tokens, chunk, result)
            if logits:
                selected = chunk if logits=='all' else chunk[-1:]
                values = linear(read_hc(selected, self.final, 'output_'), self.lm_head).float()
                result['logits'] = values[-1].clone()
                if logits=='all':
                    result['verify'] = values.argmax(-1).tolist()
        self.group.barrier()
        return results
