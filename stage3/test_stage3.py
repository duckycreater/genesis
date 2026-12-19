from .memory import make,torch
from .discovery import system,active,mismatch,words,simulate,choose
import pytest

@pytest.mark.parametrize('kind',['Delay','Soft','Hard','A','B01'])
@pytest.mark.parametrize('device',['cpu','cuda'])
def test_causal(kind,device):
    torch.manual_seed(91)
    net=make(kind,32,2,96).to(device=device,dtype=torch.double if device=='cpu' else torch.float)
    kw=dict(atol=1e-5,rtol=1e-4) if device=='cuda' else dict(atol=1e-8,rtol=1e-6)
    x=torch.randint(96,(3,13),device=device)
    def check(a,b):torch.testing.assert_close(a,b,**kw)
    z=net(x)[0]
    check(z[:,:7],net(x[:,:7])[0])
    check(z[:1],net(x[:1])[0])
    ref=net(x,serial=True)[0]
    check(z,ref)
    def grad(a):return torch.autograd.grad(a.square().mean(),tuple(net.parameters()))
    for a,b in zip(grad(z),grad(ref)):
        assert a.isfinite().all()
        check(a,b)
    valid=x>=0;valid[:,3]=False
    reset=x<0;reset[:,7]=True
    v=net(x,valid,reset)[0]
    check(v[:,7:],net(x[:,7:])[0])
    check(v[:,6],net(x[:,[0,1,2,4,5,6]])[0][:,-1])
    state=None
    for i in range(13):
        y,state=net.step(x[:,i],state,valid[:,i],reset[:,i])
        if i!=3:check(y,v[:,i])
    state=net(x[:,:5])[1]
    check(z[:,5:],net(x[:,5:],state=state)[0])

def test_discovery():
    for task,n in [('cycle',6),('erase',16),('alias',32),('delayed',16)]:
        m=system(task,n,401)
        h,_,_=active(m)
        assert mismatch(h,m) is None
        data={w:simulate(m,w) for w in words(9)}
        learned=choose(data,9)[-1]
        if task in ['cycle','alias']:assert mismatch(learned,m) is None
        if task=='delayed':assert mismatch(learned,m)=='0'*15
        if task=='alias':assert len(h[1])==2

def test_structural():
    from .structural import build
    import numpy as np
    (x,y),dev=build(401,dict(steps=8,batch=128))
    def answer(row):
        k=row[0]-1
        a=row[1:-1]
        if k<3:
            pairs=dict(zip(a[::2]-10,a[1::2]-20))
            v=pairs[row[-1]-10]
            return v if k!=2 else pairs[v]
        if k==7:
            ops=list(a-80)
            def expr():
                v=ops.pop()
                if v<4:return v
                if v==6:return -expr()
                right=expr();left=expr()
                return left+right if v==4 else left-right
            return expr()%4
        op=a-(30+10*(k-3))
        if k==5:return min(5,sum(op==0))
        if k==6:return int(np.digitize(sum((v-4)*.84**i for i,v in enumerate(op[::-1])),[-3,0,3]))
        s=0
        for v in op:
            if k==3:s=v if v<4 else (s+[1,-1][v-4])%4
            elif v==s or v==4:s=(s+1)%4
            elif v==5:s=(s+2)%4
        return s
    past=set(map(tuple,x.reshape(-1,16)))
    for a,b in dev.values():
        assert not past.intersection(map(tuple,a))
        past.update(map(tuple,a))
    for a,b in [(x.reshape(-1,16),y.reshape(-1,1)),*dev.values()]:
        assert np.array_equal(np.array([answer(row) for row in a])+110,b[:,0])
