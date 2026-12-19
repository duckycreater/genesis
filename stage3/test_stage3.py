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
