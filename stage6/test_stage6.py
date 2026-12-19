import pytest
from .transfer import *
from .acquire import fit
from .identity import signatures
from .stream import Online
from .semantic import tokens,read,predict,torch

@pytest.fixture(scope='module')
def bank():
    w,u,s=fit(list(source(701,'dot')))
    return {'W':w,'U':u}
def test_rank(bank):
    u=bank['U']
    assert u.shape==(28,4)
    assert np.allclose(u.T@u,np.eye(4))
    assert np.allclose(u@u.T@bank['W'],bank['W'])

@pytest.mark.parametrize('name',ENC)
def test_transform(name,bank):
    args=target(701,'dot','related',0,name)
    pairs,x,y,q,g=args
    assert x.shape[1]=={'embed':9,'loss':4}.get(name,6)
    assert not set(map(bytes,x))&set(map(bytes,q))
    pred=evaluate('span',bank,None,pairs,x[:4],y[:4],q)[0]
    assert (relative(pred,g)<=.01)==(name in ENC[:9])

def test_gauge(bank):
    pairs,x,y,q,_=target(719,'dot','related',1,'permute')
    f=lambda u:evaluate('span',{'U':u},None,pairs,x[:8],y[:8],q)[0]
    assert np.allclose(f(bank['U']),f(bank['U'][:,::-1]))
    assert not np.allclose(f(bank['U']),f(np.roll(bank['U'],5,axis=0)))

@pytest.mark.parametrize('rel',REL)
def test_gate(bank,rel):
    pairs,x,y,q,g=target(709,'dot',rel,1,'embed')
    a=evaluate('gate',bank,None,pairs,x[:32],y[:32],q)
    assert (a[-1]=='accept')==(rel=='related')
    assert np.allclose(a[0],g)
    assert evaluate('gate',bank,None,pairs,x[:32],y[:32],q[::-1])[-1]==a[-1]

def test_loss_counterexample():
    x=np.zeros((2,6));x[1,-1]=1
    assert np.all(encode(None,'loss',x)==0)
    assert np.ptp(grammar(x,'dot')[:,2])==1

def test_independence():
    a=list(source(701,'sum'));target(701,'sum','related',0,'affine')
    b=list(source(701,'sum'))
    assert all(np.array_equal(x,y) for x,y in zip(a[0],b[0]))
    support=target(701,'sum','related',0,'same')[1]
    assert not set(map(bytes,support))&set(map(bytes,np.vstack([u for u,v in a])))

def test_symbols():
    a,b=signatures(709)
    assert all(not r['false_merge'] and not r['miss'] for r in a if r['method']=='behavior' and r['n']==64)
    assert all(r['correct']==1 for r in b if r['n']==8)

def test_bounded_context():
    n=Online('v2');a=np.ones(6)
    for i in range(5):n.observe(a,1,i)
    assert list(n.table)==[3,4]
    assert n.predict(a[None],2)[0]==0
    n.predict(a[None],3)
    assert list(n.table)==[3,4]

def test_prompts():
    items,x,n,c=tokens(read())
    assert len(items)==588 and n.max()<=64 and len(set(c.tolist()))==2
    assert sum(v[-1] for v in items)*2==len(items)
    for i in range(64):
        assert len(set(v[-1] for v in items[:576] if v[1]==i))==1
def test_decode():
    x=torch.tensor([[2,1,0,1,2,1,0]])
    z=torch.zeros(1,7,4)
    for k in ['plain','frequency','one','suffix']:
        assert torch.allclose(predict(x,z,k)[:,-1:],predict(x,z[:,-1:],k,True))
