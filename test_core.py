from train import *
from models import scan,sequential,reflection,apply
import pytest

torch.set_num_threads(1)
kinds=['B01','A','S','R','N']

@pytest.fixture(autouse=True)
def fix():
    torch.manual_seed(19)

@pytest.mark.parametrize('device,dtype',[('cpu',torch.float64),('cuda',torch.float32)])
def test_scan(device,dtype):
    def noise(*shape):return torch.randn(*shape,dtype=dtype,device=device)
    tol=dict(atol=1e-8,rtol=1e-6) if device=='cpu' else dict(atol=1e-5,rtol=1e-4)
    for n in [1,2,3,7,31,128,257,2048]:
        a=.92*reflection(noise(2,n,2,4))
        a[:,n//2]=0
        a[0,-1]=torch.eye(4,device=device)
        u=noise(2,n,2,4);u[0,-1]=0
        h=noise(2,2,4)
        ref=sequential(a,u,h)
        actual=scan(a,u,h)
        print(device,n,'max abs',float((actual-ref).abs().max()))
        torch.testing.assert_close(actual,ref,**tol)
    assert not torch.allclose(a[:,2]@a[:,1],a[:,1]@a[:,2])
    torch.testing.assert_close(reflection(torch.zeros(4)),torch.eye(4))

def test_grad():
    args=[torch.randn(*shape,dtype=torch.float64,requires_grad=True) for shape in [(1,3,1,4,4),(1,3,1,4),(1,1,4)]]
    assert torch.autograd.gradcheck(scan,tuple(args))
    assert torch.autograd.gradcheck(reflection,(args[-1],))

@pytest.mark.parametrize('kind',kinds)
@pytest.mark.parametrize('device',['cpu','cuda'])
def test_model(kind,device):
    dtype=torch.float64 if device=='cpu' else torch.float32
    tol=dict(atol=1e-8,rtol=1e-6) if device=='cpu' else dict(atol=1e-5,rtol=1e-4)
    def close(a,b):torch.testing.assert_close(a,b,**tol)
    net=Model(kind,16,2,32).to(device=device,dtype=dtype)
    x=torch.randint(32,(2,17),device=device)
    z=net(x)[0]
    assert z.shape==(2,17,32) and torch.isfinite(z).all()
    close(z,net(x.flip(0))[0].flip(0))
    close(z[:1],net(x[:1])[0])
    close(z[:,:6],net(torch.cat((x[:,:6],x[:,6:]^7),1))[0][:,:6])
    valid=torch.ones_like(x,dtype=torch.bool)
    valid[0,3:5]=False; valid[1,-1]=False
    reset=torch.zeros_like(valid); reset[0,6]=True;reset[1,8]=True
    with pytest.raises(ValueError):net(x,valid,~valid)
    packed=net(x,valid,reset)[0]
    close(packed[0,6:],net(x[:1,6:])[0][0])
    close(packed[1,8:-1],net(x[1:,8:-1])[0][0])
    close(packed[0,5],net(x[:1,[0,1,2,5]])[0][0,-1])
    for masks,expected in [((valid,reset),packed),((torch.ones_like(valid),torch.zeros_like(reset)),z)]:
        v,r=masks
        pre,s=net(x[:,:3],v[:,:3],r[:,:3])
        pieces=[pre]
        for j in range(3,17):
            out,s=net.step(x[:,j],s,v[:,j],r[:,j])
            pieces.append(out[:,None])
        close(torch.cat(pieces,1)[v],expected[v])
    g=torch.autograd.grad(packed[valid].sum(),tuple(net.parameters()))
    ref=net(x,valid,reset,serial=True)[0]
    close(ref,packed)
    grads=torch.autograd.grad(ref[valid].sum(),tuple(net.parameters()))
    for a,b in zip(g,grads):
        assert a.isfinite().all()
        close(a,b)
    with torch.no_grad():
        long=net(torch.randint(32,(1,1024),device=device))[0]
        assert long.isfinite().all()

def test_mask_accumulation():
    x=torch.randint(16,(2,6))
    valid=x>=0;valid[0,-2:]=False
    reset=x<0;reset[1,2]=True
    y=targets(x,valid,reset)
    assert y[0,3:].eq(-100).all() and y[1,1]==-100 and y[:,0].equal(x[:,1])
    for dtype in [torch.float32,torch.float64]:
        net=Model('S',16,1,16).to(dtype)
        opt=optimizer(net,.01)
        assert update(net,opt,x,torch.full_like(y,-100),1,{},False) is None and not opt.state
        def loss(i):
            z=net(x[i],valid[i],reset[i])[0]
            return F.cross_entropy(z.flatten(0,1),y[i].flatten(),reduction='sum')/(y!=-100).sum()
        full=torch.autograd.grad(loss(slice(None)),tuple(net.parameters()))
        for i in range(2):loss(slice(i,i+1)).backward()
        for p,g in zip(net.parameters(),full):torch.testing.assert_close(p.grad,g)

@pytest.mark.parametrize('kind',kinds)
def test_resume_overfit(kind,tmp_path):
    c=dict(steps=60,lr=.01)
    net=Model(kind,16,1,16).double()
    opt=optimizer(net,c['lr'])
    x=torch.randint(16,(4,6));y=x.roll(-1,1)
    def steps(a,b):
        return [update(net,opt,x,y,i,c)[0] for i in range(a,b+1)]
    first=steps(1,5)
    p=tmp_path/'check.pt'
    token=checkpoint(p,net,opt,dict(step=5))
    ref=steps(6,10)
    expected=[v.clone() for v in net.parameters()]
    moments=[d['exp_avg'].clone() for d in opt.state.values()]
    assert restore(p,token,net,opt)['step']==5
    assert ref==steps(6,10)
    assert all(torch.equal(a,b) for a,b in zip(expected,net.parameters()))
    assert all(torch.equal(a,d['exp_avg']) for a,d in zip(moments,opt.state.values()))
    with pytest.raises(ValueError):restore(p,'bad',net,opt)
    final=steps(11,60)[-1]
    print('overfit',kind,first[0],final)
    assert final<first[0]*.25

def test_permutations():
    x=np.array(list(itertools.product(range(6),repeat=3)))
    for seq,y in zip(x,labels(x)):
        assert perms[y]==tuple(perms[seq[2]][perms[seq[1]][perms[seq[0]][j]]] for j in range(3))
