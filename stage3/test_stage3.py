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

def test_belief():
    import itertools,numpy as np
    from .stress import posterior
    obs=np.array([[0,1,1,0],[1,1,0,1]])
    out,rate=posterior(obs,.08,.24,2)
    assert rate==0
    for i,row in enumerate(obs):
        for t in range(1,5):
            poss=list(itertools.product([0,1],repeat=t))
            w=np.array([.5*np.prod([.92 if a==b else .08 for a,b in zip(z,z[1:])])*
                      np.prod([.76 if a==b else .24 for a,b in zip(z,row)]) for z in poss])
            assert abs(out[i,t-1]-np.average([z[-1] for z in poss],weights=w))<1e-10

def test_tree_order():
    from .binary import Predictor,words
    net=Predictor()
    logits=net.tree(5)
    for v,w in zip(logits,words(5)):
        h=torch.zeros(1,32)
        for op in w:h=net.cell(torch.eye(2)[int(op):int(op)+1],h)
        torch.testing.assert_close(net.read(h).squeeze(),v)

def test_independent_oracle():
    from .audit import oracle,np
    from train import labels
    x=np.random.default_rng(19).integers(6,size=(192,128))
    assert np.array_equal(oracle(x)[:,-1],labels(x))

def test_memory_formula():
    from .memory import Memory
    for kind in ['Soft','Hard']:
        block=Memory(16,kind).double()
        x=torch.randn(4,11,16,dtype=torch.double)
        v,g,p=block.project(x).split((16,16,8),-1)
        k=block.address(p)
        torch.testing.assert_close(k.sum(-1),torch.ones_like(g[:,:,0]))
        if kind=='Hard':assert ((k==0)|(k==1)).all()
        for t in range(11):
            dot=(k[:,:t]*k[:,t:t+1]).sum(-1)
            read=(dot[...,None]*v[:,1:t+1]).sum(1)/(1+dot.sum(1,keepdim=True))
            torch.testing.assert_close(block.dense(x,None)[0][:,t],v[:,t]+g[:,t].sigmoid()*read)
