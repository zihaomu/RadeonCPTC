"""Validate the fixed-order HIP scorer with FP32 rounding after every operation."""
import torch
from rcptc_native.attention import index_scores


def check(n,groups):
    pos=groups*4-n+2
    q=torch.randn(n,4,128)
    k=torch.randn(groups,128).bfloat16()
    k[-2]=k[0]
    k[2]=k[1]
    q[0]=0
    # These binary fractions have exact products. Repeated FP32 additions give
    # an independent, bitwise oracle even on CPUs without native FMA.
    q=(q*128).round()/128
    k=(k.float()*128).round().bfloat16()/128
    x=torch.zeros(n,4,groups)
    for j in range(128):
        x+=q[:,:,j,None]*k[:,j].float()
    x=x.relu()
    expected=(x[:,0]+x[:,1])+(x[:,2]+x[:,3])
    expected.masked_fill_(torch.arange(groups)[None,:]>=(pos+1+torch.arange(n)[:,None])//4,-torch.inf)
    for _ in range(2):
        result=index_scores(q.cuda(),k.cuda(),pos).cpu()
        torch.testing.assert_close(result,expected,rtol=0,atol=0)
    assert result[0].argsort(descending=True,stable=True)[:512].tolist()==list(range(512))
    print('index OK',n,groups,flush=True)


if __name__=='__main__':
    torch.manual_seed(8)
    for shape in [(1,513),(64,1024),(17,514),(1,32768),(1,262143)]:
        check(*shape)
