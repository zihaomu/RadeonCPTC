"""Optional real ROCm checks. Requires RCPTC_HIP_LIB and a local MODEL."""
import os
import torch
from rcptc_native.weights import Experts, Weights, invoke
from rcptc_native.attention import pack, unpack, signs, hadamard, gather


def test_scan(lib):
    t = 7
    qk = torch.randn((t, 4096), device='cuda')/12
    v = torch.randn((t, 4096), device='cuda')
    decay, beta = torch.rand((2, t, 32), device='cuda')
    s = torch.randn((32, 128, 128), device='cuda')
    o, ref = torch.empty_like(v), s.clone()
    invoke(lib.rcptc_gdn, [qk, v, decay, beta, s, o], t)
    for i in range(t):
        q, k = qk[i].view(2, 16, 128).repeat_interleave(2, 1)
        ref *= decay[i, :, None, None]
        d = beta[i, :, None]*(v[i].view(32, 128)-(ref*k[:, None]).sum(-1))
        ref += d[:, :, None]*k[:, None]
        torch.testing.assert_close(o[i].view(32, 128), (ref*q[:, None]).sum(-1),
                                   rtol=2.e-5, atol=3.e-6)
    torch.testing.assert_close(s, ref, rtol=2.e-5, atol=3.e-6)


def test_experts(model):
    bank = Experts(model, 0, 'cuda', 0, 1)
    ends = torch.full((256,), 17, dtype=torch.int, device='cuda')
    ends[:2] = 1
    for down, (codes, scale, book) in enumerate(bank.banks):
        n, k = codes.shape[1], codes.shape[2]*2
        x = torch.randn((17, k*(1+down)), device='cuda').bfloat16()
        y = bank.project(x, ends, down)
        a = torch.empty((17, k), device='cuda', dtype=torch.int8)
        s = torch.empty((17, k//128), device='cuda')
        invoke(bank.lib.rcptc_transform, [x, a, s], 17, k, down)
        for expert, sl in [(0, slice(0, 1)), (2, slice(1, 17))]:
            raw = codes[expert]
            q = torch.stack((raw & 15, raw >> 4), -1).int().view(-1, 128, k)
            idx = sum(q.roll(j, 1) << (4*j) for j in range(4))
            w = book[idx.long()].view(n, k).float()
            acc = 0.
            for j in range(k//128):
                span = slice(128*j, 128*(j+1))
                dots = a[sl, span].float()@w[:, span].T
                acc = acc+dots*(s[sl, j:j+1]*scale[expert, n+j])
            ref = (acc*scale[expert, :n]).bfloat16()
            torch.testing.assert_close(y[sl], ref, rtol=0, atol=0)


def test_kv():
    x = torch.randn((13, 2, 2, 256), device='cuda')
    sign = signs(x.device)
    a = pack(x, sign)
    assert a.shape==(13, 2, 260)
    assert torch.equal(a, torch.cat([pack(x[:3], sign), pack(x[3:], sign)]))
    ids = torch.tensor([[2, 4, 6], [12, 1, 1]], device=x.device)
    assert torch.equal(gather(a, ids), unpack(a).bfloat16()[ids])
    outside = torch.tensor([[-1, len(x)]], device=x.device)
    assert gather(a, outside).count_nonzero().item()==0
    y = hadamard(unpack(a), 256)*sign/16
    assert torch.linalg.vector_norm(x-y) < .15*torch.linalg.vector_norm(x)


if __name__ == '__main__':
    torch.manual_seed(7)
    m = Weights(os.environ['MODEL'])
    test_scan(m.lib)
    test_kv()
    test_experts(m)
    print('GDN, rotated KV and routed MAD/CPTC checks passed')
