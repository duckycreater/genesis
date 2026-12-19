from .tasks import build,offsets,cfg,families
from .candidates import make
import itertools,torch,pytest,numpy as np
from train import table

def oracle(row):
    k=int(row[0])-1
    op=(row[1:-1]-offsets[k]).tolist()
    if k==0:
        p=list(itertools.permutations(range(3)))
        v=(0,1,2)
        for i in op:v=tuple(p[i][j] for j in v)
        return p.index(v)
    if k==1:return sum(op)%5
    if k==2:
        last=max([i for i,t in enumerate(op) if t<4],default=-1)
        return ((op[last] if last>=0 else 0)+sum(1 if t==4 else -1 for t in op[last+1:]))%4
    if k==3:
        a=0
        for t in op:
            if t==a or t==4:a=(a+1)%4
            elif t==5:a=(a+2)%4
        return a
    if k==4:
        s='a'
        for t in op:s=s.translate(str.maketrans('abcd',['bbcd','accd','abdd','abca','dcba'][t]))
        return 'abcd'.index(s)
    if k==5:
        def expr():
            a=op.pop()
            if a==7:return -expr()
            if a<5:return a
            r=expr();l=expr()
            return l+r if a==5 else l-r
        y=expr()
        assert not op
        return y%5
    if k==6:return min(5,op.count(0))
    return dict(divmod(v,4) for v in op)[row[-1]-70]

def test_tasks():
    (x,y),dev,fp=build(103,16)
    assert build(103,16)[2]==fp
    seen=set(map(tuple,x.reshape(-1,10)))
    for a,b in [*dev.values(),(x.reshape(-1,10),y.reshape(-1,1))]:
        assert np.array_equal([oracle(v)+88 for v in a],b[:,0])
    for name,(a,b) in dev.items():
        assert not seen.intersection(map(tuple,a))
        seen.update(map(tuple,a))

@pytest.mark.parametrize('kind',cfg['models'])
@pytest.mark.parametrize('device',['cpu','cuda'])
def test_net(kind,device):
    torch.manual_seed(211)
    dt=torch.float64 if device=='cpu' else torch.float32
    kw=dict(atol=1e-8,rtol=1e-6) if device=='cpu' else dict(atol=1e-5,rtol=1e-4)
    def close(x,y):torch.testing.assert_close(x,y,**kw)
    net=make(kind).to(device=device,dtype=dt)
    x=torch.randint(96,(3,10),device=device)
    z=net(x)[0]
    assert z.shape==(3,10,96)
    close(z[:,:4],net(x[:,:4])[0])
    close(z[:1],net(x[:1])[0])
    v=x>=0;v[:,4]=False
    r=x<0;r[:,6]=True
    q=net(x,v,r)[0]
    close(q[:,6:],net(x[:,6:])[0])
    close(q[:,5],net(x[:,[0,1,2,3,5]])[0][:,-1])
    s=None
    for j in range(x.size(1)):
        y,s=net.step(x[:,j],s,v[:,j],r[:,j])
        if j!=4:close(q[:,j],y)
    ref=net(x,serial=True)[0]
    close(z,ref)
    def grad(w):return torch.autograd.grad(w.square().mean(),tuple(net.parameters()))
    for a,b in zip(grad(z),grad(ref)):
        assert a.isfinite().all()
        close(a,b)
    if kind in ('Map','Center'):
        layer=net.blocks[0].mix
        a,u=layer.factors(net.embed(x),v,r)
        if kind=='Map':
            assert (a>=0).all()
            close(a.sum(-2)[~r],torch.ones_like(u[~r]))
        else:
            close((a.mT@a)[~r],torch.eye(4,device=device,dtype=dt).expand_as(a)[~r])
    with torch.no_grad():
        assert net(x.repeat(1,103))[0].isfinite().all()

@pytest.mark.parametrize('kind',['Center','Map'])
def test_gradcheck(kind):
    layer=make(kind,8,1).blocks[0].mix.double()
    x=torch.randn(1,3,8,dtype=torch.float64,requires_grad=True)
    ok=torch.ones((1,3),dtype=torch.bool)
    assert torch.autograd.gradcheck(lambda v:layer(v,ok,~ok,None,False)[0],(x,))

def test_attenuation():
    torch.manual_seed(103)
    n=make('N',match=False).double()
    torch.manual_seed(103)
    cap=make('Ncap',match=False).double()
    assert all(torch.equal(v,w) for v,w in zip(n.parameters(),cap.parameters()))
    x=torch.randint(96,(3,8))
    a,u=n.blocks[0].mix.factors(n.embed(x),x>0,x<0)
    b,v=cap.blocks[0].mix.factors(cap.embed(x),x>0,x<0)
    torch.testing.assert_close(a[x>0]/4,b[x>0])
    torch.testing.assert_close(u,v)
    torch.testing.assert_close(cap(x)[0],cap(x,serial=True)[0])

def test_tables():
    from .dictionary import exact,compose,targets
    for k in range(5):
        T=exact(k)
        m=T.shape[1]
        ops=np.array(list(itertools.product(range(len(T)),repeat=4)))
        mat=torch.eye(m,dtype=torch.float64)[torch.LongTensor(T)]
        z=compose(mat,torch.LongTensor(ops))
        assert np.array_equal(z.argmax(-1).numpy(),targets(T,ops))
        assert np.array_equal([oracle(np.array([k+1,*(list(row+offsets[k])),85])) for row in ops],targets(T,ops))
        assert (z.sum(-1)==1).all()
    # Known right action in the exact S3 representation.
    for i,j in itertools.product(range(6),repeat=2):
        assert np.array_equal(table[:,j][table[:,i]],table[:,table[i,j]])


@torch.no_grad()
def test_consolidation():
    from .consolidate import nearest,transitions,snapped
    torch.manual_seed(19)
    net=make('N',64,2,16,False)
    x=torch.randint(1,7,(19,9))
    c=torch.randn(6,64)
    m=transitions(net,c)
    path,pred=snapped(net,c,m,x,6)
    h=None
    block=net.blocks[0]
    v=x[:,0:1]>0
    for t in range(x.shape[1]):
        a=block.norm(net.embed(x[:,t:t+1]))
        z=block.mix(a,v,~v,h,True)[1].flatten(1)
        assert torch.equal(nearest(z,c),path[:,t])
        h=c[path[:,t]].view(len(x),16,4)
    z=net.embed(x)+block.out(c[path])
    l,r=block.up(block.norm2(z)).chunk(2,-1)
    z=z+block.down(torch.nn.functional.silu(l)*r)
    z,_=net.blocks[1](z,x>0,x<0,None,False,True)
    assert torch.equal((net.norm(z)@net.embed.weight.T).argmax(-1)-8,pred)
    assert not block.mix._forward_hooks
