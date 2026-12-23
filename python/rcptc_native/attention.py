"""QSA and a rotated 4-bit KV cache. See THIRD_PARTY.md for format provenance."""
import torch
from .numerics import linear, uniform, ordered_qsa, bf16_index
from .paging import Page
from .accelerate import fused, rotate
from .weights import hadamard, invoke, library

SIGNS = (0xa80e5d37, 0xa09eeca0, 0x74da0220, 0x1e739660,
         0x63a4ec35, 0x42061f18, 0x392919a2, 0xb850ed2e)


def norm(x, w):
    z = x.float()
    return z*torch.rsqrt(z.square().mean(-1, keepdim=True)+1.e-6)*(1+w.float())


def rope(x, positions):
    theta = 10000000.**(-torch.arange(32, device=x.device)/32)
    angles = positions[:, None, None]*theta
    c, s = angles.cos(), angles.sin()
    a, b = x[..., :64].chunk(2, -1)
    return torch.cat((a*c-b*s, b*c+a*s, x[..., 64:]), -1)


def signs(device):
    return torch.tensor([1-2*((SIGNS[i//32]>>(i%32))&1) for i in range(256)],
                        device=device, dtype=torch.float32)


def pack(kv, sign):
    # Logical [token, K/V, head, width] -> [token, head, 260 bytes].
    z = rotate(kv.transpose(1, 2),sign) if fused.get() else hadamard(kv.transpose(1, 2)*sign, 256)/16
    peak = z.abs().amax(-1, keepdim=True)
    best = torch.full_like(peak, torch.inf)
    chosen = torch.zeros_like(peak)
    for j in range(16):
        step = (peak*((32-j)/240)).clamp(max=8192).half().float()
        code = (z*torch.where(step>0, step.reciprocal(), 0.)).floor().clamp(-8, 7)
        err = ((code+0.5)*step-z).square().sum(-1, keepdim=True)
        chosen = torch.where(err<best, step, chosen)
        best = torch.minimum(err, best)
    q = (z*torch.where(chosen>0, chosen.reciprocal(), 0.)).floor().clamp(-8, 7)
    q = q.to(torch.int8).byte() & 15
    bits = (q[..., ::2] | q[..., 1::2]<<4).flatten(-2)
    return torch.cat((bits, chosen.half().contiguous().view(torch.uint8).flatten(-2)), -1)


def unpack(data):
    x = data[..., :256]
    q = torch.stack((x & 15, x >> 4), -1).view(len(x), 2, 2, 256)
    scale = data[..., 256:].contiguous().view(torch.float16).float()
    return (((q ^ 8).float()-7.5)*scale[..., None]).transpose(1, 2)


def gather(cache, ids):
    if (cache.dtype!=torch.uint8 or cache.shape[1:]!=(2, 260) or
            ids.ndim!=2 or ids.dtype!=torch.long or not ids.numel()):
        raise ValueError('invalid i4r cache or query')
    out = torch.empty((*ids.shape, 2, 2, 256), dtype=torch.bfloat16, device=ids.device)
    invoke(library().rcptc_selected_kv, [cache, ids.contiguous(), out], len(cache), ids.numel())
    return out


def index_scores(query, keys, pos):
    if (query.ndim!=3 or query.shape[1:]!=(4,128) or keys.ndim!=2 or
            keys.shape!=(int(pos+len(query))//4,128) or query.dtype!=torch.float32 or
            keys.dtype!=torch.bfloat16 or not query.is_cuda):
        raise ValueError('invalid QSA query, key or cursor')
    scores=query.new_empty((len(query),len(keys)))
    invoke(library().rcptc_qsa_scores,[query.contiguous(),keys.contiguous(),scores],
           len(query),len(keys),pos)
    return scores


def index_operand(x):
    return x.bfloat16().float() if bf16_index.get() else x


def attention(x, w, state, pos, sign, mode, forecast=None):
    """Append immutable cache blocks. Each query has its own causal block cutoff."""
    m = len(x)
    # A verifier tile includes masked future positions. Keep the greedy
    # attention lengths and reduction order in the strict short-row control.
    if uniform.get() and 1<m<=4:
        return torch.cat([attention(x[i:i+1], w, state, pos+i, sign, mode) for i in range(m)])
    device = x.device
    p = torch.arange(pos, pos+m, device=device)
    q, gate = (linear(x, w['attn_qg'])).view(m, 16, 512).chunk(2, -1)
    q = rope(norm(q, w['attn_q_norm']), p)
    k = rope(norm((linear(x, w['attn_k'])).view(m, 2, 256), w['attn_k_norm']), p)
    v = (linear(x, w['attn_v'])).view(m, 2, 256)
    kv = torch.stack((k, v), 1).bfloat16()
    qk = (linear(x, w['qsa_qk'])).view(m, 5, 128)
    index_q = index_operand(rope(index_operand(norm(qk[:, :4], w['qsa_q_norm'])), p))
    old = state.get('tail', qk[:0, 4])
    raw = torch.cat((old, qk[:, 4]))
    size = len(raw)//4*4
    state['tail'] = raw[size:].clone()
    if size:
        pooled = raw[:size].view(-1, 4, 128).float().mean(1).bfloat16()
        positions = torch.arange(pos-len(old), pos-len(old)+size, 4, device=device)
        index = rope(index_operand(norm(pooled[:, None], w['qsa_k_norm'])), positions).squeeze(1)
        state['keys'] = state.get('keys', ())+ (index.bfloat16(),)
    blocks = state.get('keys', ())
    if mode == 'i4r':
        kv = pack(kv, sign)
        q = rotate(q,sign) if fused.get() else hadamard(q*sign, 256)/16
    state['kv'] = state.get('kv', ())+ (kv,)
    pages = state['kv']
    pager = pages[0].pager if isinstance(pages[0], Page) else None
    all_kv = None if pager else torch.cat(pages)
    if (sum(map(len, pages)) if pager else len(all_kv)) != pos+m:
        raise RuntimeError('KV cursor mismatch')
    keys = torch.cat(blocks) if blocks else None
    outputs = []
    # Avoid materializing the entire sequence x context attention mask.
    for start in range(0, m, 64):
        sl = slice(start, start+64)
        visible = (p[sl]+1)[:, None]
        count = (pos+min(start+64, m))//4
        if count<=512:
            indices = torch.arange(min(pos+start+64, pos+m), device=device)[None, :]
            mask = indices < visible
            indices = indices.expand(len(visible), -1)
        else:
            if ordered_qsa.get():
                score=index_scores(index_q[sl],keys[:count],pos+start)
            else:
                score = (index_q[sl].float() @ keys[:count].T.float()).relu().sum(1)
                score.masked_fill_(torch.arange(count, device=device)[None, :] >= visible//4, -torch.inf)
            # The reference control breaks tied block scores by increasing
            # absolute group ID, including at the 512-block cutoff.
            top = (score.argsort(dim=1, descending=True, stable=True)[:, :512]
                   if uniform.get() or ordered_qsa.get() else score.topk(512).indices)
            if forecast is not None:
                forecast.observe(top)
            body = (top[:, :, None]*4+torch.arange(4, device=device)).flatten(1)
            tail = visible//4*4+torch.arange(3, device=device)
            indices = torch.cat((body, tail), 1)
            mask = (indices//4 < visible//4) | ((indices//4 == visible//4) & (indices<visible))
            # Some rows in a tile can have fewer than 512 complete groups.
            mask[:, :2048] = body//4 < visible//4
            indices = indices.clamp_max(pos+m-1)
        if pager:
            packed = pager.collect(pages, indices, forecast.staging if forecast else None)
            local = torch.arange(indices.numel(), device=device).view_as(indices)
            selected = gather(packed, local)
        else:
            selected = gather(all_kv, indices) if mode=='i4r' else all_kv[indices]
        k, v = selected.unbind(2)
        query = q[sl].reshape(-1, 2, 8, 256).bfloat16()
        score = (query@k.transpose(1, 2).transpose(2, 3)).float()/16
        prob = score.masked_fill(~mask[:, None, None, :], -torch.inf).softmax(-1)
        outputs.append((prob.bfloat16()@v.transpose(1, 2)).reshape(-1, 4096))
    o = torch.cat(outputs).float()
    if mode == 'i4r':
        o = rotate(o,sign,True) if fused.get() else (hadamard(o, 256).view(-1, 16, 256)*sign/16).reshape(m, 4096)
    return linear((o*gate.reshape(m, -1).float().sigmoid()).bfloat16(), w['attn_output'])
