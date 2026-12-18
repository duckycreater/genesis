from probes import *
from bit_probe import packed
import torch

def test_masks():
    for s in A:
        args,y=generate(20,s)
        assert np.array_equal(brute(*args),packed(*args))
        assert np.array_equal(solve(*args,6)[0],packed(*args))
    assert intervals('ABABCC',1)[0]==set('AC')
    args,y=generate(200156)
    assert y==3 and solve(*args,2)[0].argmax()!=y
    assert solve(*args,0)[0].argmax()==y
    for seed in range(100):
        (s,C,x),y=generate(seed)
        # Independent marginal product, column vector convention.
        v=np.eye(4)[x]
        for j in s:v=np.eye(4)[C[j]].mean(0).T@v
        assert np.array_equal(v,solve(s,C,x,0)[0])

def test_delta():
    n=32
    m=np.zeros((64,n))
    a,c=np.eye(n)[:2]
    old=m.copy()
    for key,value in [(a,0),(c,1),(a,2)]:
        m+=np.outer(np.eye(64)[value]-m@key,key)
    assert np.array_equal(m@a,np.eye(64)[2])
    assert np.array_equal(m@c,np.eye(64)[1])
    assert not old.any()
    for corr in (0,.5,.9,.99):
        k=corr*a+np.sqrt(1-corr**2)*c
        updated=m+np.outer(np.eye(64)[5]-m@k,k)
        np.testing.assert_allclose((updated-m)@a,corr*(np.eye(64)[5]-m@k))
        np.testing.assert_allclose(updated@k,np.eye(64)[5],atol=1e-14)

def weighted(logits,enumerate_all):
    # Two names, one repeated three times and one singleton.
    s=(0,1,0,0)
    C=(((0,1,2,3),(1,0,2,3)),((1,2,3,0),(3,2,1,0)))
    prob=logits.softmax(-1)
    if enumerate_all:
        result=[logits.new_zeros(()) for _ in range(4)]
        for a in itertools.product(range(2),repeat=2):
            x=0
            for j in s:x=C[j][a[j]][x]
            result[x]+=prob[0,a[0]]*prob[1,a[1]]
        return torch.stack(result)
    rows={(0,None):1}
    for t,j in enumerate(s):
        new={}
        for (x,held),w in rows.items():
            fresh=j==1 or held is None
            for u in (range(2) if fresh else (held,)):
                key=(C[j][u][x],held if j else u if t<3 else None)
                new[key]=new.get(key,0)+w*(prob[j,u] if fresh else 1)
        rows=new
    return torch.stack([rows.get((x,None),logits.new_zeros(())) for x in range(4)])

def test_genesis_gradient():
    for v in [.7,24.]:
        L=torch.tensor([[v,-.3],[-1.1,.5]],dtype=torch.float64,requires_grad=True)
        q,p=weighted(L,False),weighted(L,True)
        assert abs(q.sum()-1)<1e-12
        torch.testing.assert_close(q,p)
        y=p.masked_fill(p==0,torch.inf).argmin()
        f=lambda x:-weighted(x,False)[y].log()
        g=torch.autograd.grad(f(L),L)[0]
        exact=torch.autograd.grad(-p[y].log(),L)[0]
        diff=torch.stack([(f(L+d)-f(L-d))/2e-5 for d in torch.eye(4,dtype=L.dtype).view(4,2,2)*1e-5]).view_as(L)
        print('min probability',float(p[y].detach()),'max error',float((g-diff).abs().max().detach()))
        assert (g-exact).abs().max()<1e-10 and (g-diff).abs().max()<1e-6

