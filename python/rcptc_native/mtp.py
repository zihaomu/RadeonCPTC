"""Experimental, opt-in Qwen4 MTP verifier. Greedy only."""
from dataclasses import replace
import torch
import torch.nn.functional as F
from .attention import attention, norm
from .model import EOS, FF, QSA, HC, read_hc


class Draft:
    """Layer 40 uses a private history shifted by one trunk token."""
    def __init__(self, model):
        self.model = model
        self.device = model.devices[0]
        def read(name):
            return model.source.dense(name+'.weight', self.device)
        keys = [p+k for p in ('attn_', 'ffn_') for k in (*HC, 'hc_inject')]
        keys += ['output_'+k for k in HC]
        keys += ['pre_fc_norm_hidden', 'pre_fc_norm_embedding', 'fc_embedding', 'fc_hidden']
        self.w = {k: read('mtp.'+k) for k in keys}
        self.w.update({k: read('blk.40.'+k) for k in QSA+FF})
        # Materialize the small draft layer once. The main expert banks remain packed.
        self.router = []
        for part in ('gate_up', 'down'):
            rows, cols = (1024, 2048) if part=='gate_up' else (2048, 512)
            target = torch.empty(256, rows, cols, device=self.device, dtype=torch.bfloat16)
            for i in range(256):
                target[i] = read(f'blk.40.ffn_{part}_exps.{i}')
            self.router.append(target)

    def moe(self, x):
        w = self.w
        logits = (x@w['ffn_gate_inp'].T).float()
        best, ids = logits.topk(8, dim=1)
        order = ids.flatten().argsort(stable=True)
        source = x[order//8]
        ends = torch.bincount(ids.flatten(), minlength=256).cumsum(0).tolist()
        output = torch.empty_like(source)
        lo = 0
        for e, end in enumerate(ends):
            if lo!=end:
                g, u = F.linear(source[lo:end], self.router[0][e]).chunk(2, -1)
                output[lo:end] = F.linear(F.silu(g)*u, self.router[1][e])
                lo = end
        routed = output[order.argsort()].view(-1, 8, 2048)
        shared_g, shared_u = F.linear(x, w['ffn_gate_up_shexp']).chunk(2, -1)
        shared = F.linear(F.silu(shared_g)*shared_u, w['ffn_down_shexp'])
        return ((best.softmax(1)[:, :, None]*routed).sum(1)+
                shared*F.linear(x, w['ffn_gate_shexp']).float().sigmoid())

    def forward(self, hidden, tokens, pos, state):
        w = self.w
        e = self.model.embed[torch.tensor(tokens, device=self.device)]
        emb = norm(e, w['pre_fc_norm_embedding']).bfloat16()@w['fc_embedding'].T
        z = norm(hidden.flatten(1), w['pre_fc_norm_hidden']).view_as(hidden)
        h = ((z.bfloat16()@w['fc_hidden'].T)+emb[:, None]).bfloat16()
        x, gate = read_hc(h, w, 'attn_')
        y = attention(x, w, state, pos, self.model.sign, self.model.kv)
        h = (h+gate*y[:, None]).bfloat16()
        x, gate = read_hc(h, w, 'ffn_')
        return (h+gate*self.moe(x)[:, None]).bfloat16()

    def advance(self, previous, tokens, h, result):
        pos = previous.get('length', 0)
        state = previous.get('draft', {}).copy()
        if pos:
            if 'carry' not in previous:
                raise ValueError('MTP requires a compatible draft history')
            self.forward(torch.cat((previous['carry'], h[:-1])), tokens, pos-1, state)
        elif len(tokens)>1:
            self.forward(h[:-1], tokens[1:], 0, state)
        result.update(carry=h[-1:].clone(), draft=state)

    @torch.inference_mode()
    def propose(self, frame, depth):
        hidden, token = frame.state['carry'], frame.pending
        state = frame.state['draft'].copy()
        proposals = []
        for i in range(depth):
            hidden = self.forward(hidden, [token], len(frame.history)-1+i, state)
            # Full vocabulary head keeps the reference independent of the optional shortlist.
            token = (read_hc(hidden, self.w, 'output_')@self.model.lm_head.T).argmax().item()
            proposals.append(token)
            if token in EOS:
                break
        return proposals


def verify(model, frame, proposed):
    """Return accepted tokens and a bonus/correction. Rejects never publish a suffix."""
    if frame.pending is None or frame.stop or not proposed:
        raise ValueError('expected a live pending token and draft')
    inputs = [frame.pending, *proposed]
    trial = model.step(frame.state, inputs, logits='all')
    expected = trial.pop('verify')
    kept = []
    for token, candidate in zip(expected, proposed):
        if token!=candidate:
            break
        kept.append(token)
        if token in EOS:
            break
    outputs = kept.copy()
    if not kept or kept[-1] not in EOS:
        outputs.append(expected[len(kept)])
    consumed = inputs[:len(outputs)]
    # Only an all-accepted, non-EOS block may retain the speculative state.
    if len(consumed)!=len(inputs):
        trial = model.step(frame.state, consumed)
    return (replace(frame, history=frame.history+tuple(consumed), state=trial,
                    pending=outputs[-1], emitted=frame.emitted+len(outputs),
                    stop='eos' if outputs[-1] in EOS else ''), outputs, len(kept))


def advance(model, frame, depth):
    """Execute one committed round. Return the actual proposed/accepted counts."""
    if not depth:
        result = frame.next(model)
        return result, [result.pending], 0, 0
    if depth not in (1, 2, 3) or model.draft is None:
        raise ValueError('missing compatible draft')
    proposals = model.draft.propose(frame, depth)
    result, tokens, accepted = verify(model, frame, proposals)
    return result, tokens, len(proposals), accepted
