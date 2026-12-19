from .relations import torch,make,kinds,edges
import pytest

def test_edges():
    torch.manual_seed(403)
    a=torch.randint(6,(7,37));v=torch.rand(a.shape)>.22;r=(torch.rand(a.shape)<.12)&v
    ix=edges(a,v,r,37)
    assert torch.equal(ix,edges(11-a,v,r,37))
    for i in range(len(a)):
        curr=[]
        for j in range(37):
            if r[i,j]:curr=[]
            if not v[i,j]:continue
            matches=[l for l,pos in enumerate(curr) if a[i,pos-1]==a[i,j]]
            prior=curr[-1] if curr else 0
            m=curr[matches[-1]] if matches else 0
            curr.append(j+1)
            s=curr[matches[-1]+1] if matches else 0
            assert ix[i,j].tolist()==[prior,m,s]

@pytest.mark.parametrize('kind',kinds)
@pytest.mark.parametrize('device',['cpu','cuda'])
def test_model(kind,device):
    torch.manual_seed(513)
    net=make(kind,32,2,128).to(device=device,dtype=torch.float64 if device=='cpu' else torch.float32)
    ids=torch.randint(8,(3,17),device=device)
    valid=ids>=0;valid[:,6]=False
    reset=ids<0;reset[:,10]=True
    kw=dict(atol=1e-8,rtol=1e-6) if device=='cpu' else dict(atol=1e-5,rtol=1e-4)
    def check(a,b):torch.testing.assert_close(a,b,**kw)
    z=net(ids,valid,reset)[0]
    test=net(ids,valid,reset,serial=True)[0]
    check(z[valid],test[valid])
    check(z[:,10:],net(ids[:,10:])[0])
    check(z[:,9],net(ids[:,[0,1,2,3,4,5,7,8,9]])[0][:,-1])
    check(z[:,:6],net(ids[:,:6])[0])
    check(z[:1],net(ids[:1],valid[:1],reset[:1])[0])
    def grad(v):return torch.autograd.grad(v[valid].square().mean(),tuple(net.parameters()))
    for u,v in zip(grad(z),grad(test)):
        check(u,v)
        assert u.isfinite().all()
    s=net(ids[:,:5])[1]
    check(z[:,5:],net(ids[:,5:],valid[:,5:],reset[:,5:],s)[0])
    check(z[:,5],net.step(ids[:,5],s)[0])

def test_control_gradient():
    torch.manual_seed(11)
    m=make('Route',16,1,32).double()
    ids=torch.tensor([[1,2,1,4,1]])
    w=m.blocks[0].control
    f=lambda:m(ids)[0][:,-1,0].sum()
    grad=torch.autograd.grad(f(),w)[0]
    with torch.no_grad():
        d=torch.randn_like(w)
        w.add_(1e-5*d);a=f()
        w.sub_(2e-5*d);b=f()
        torch.testing.assert_close((a-b)/2e-5,(grad*d).sum(),atol=1e-8,rtol=1e-6)

def test_rename_invariant_controller():
    from .relations import edges
    x=torch.tensor([[4,5,4,4,8,5]])
    def role(x):
        i=edges(x,x>0,x<0,6)
        return (i[:,:,1]>0).long()*(1+(i[:,:,1]==i[:,:,0]).long())
    assert role(x).tolist()==[[0,0,1,2,0,1]]
    assert torch.equal(role(x),role(10-x))
