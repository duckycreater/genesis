import numpy as np
import pytest,torch
from .paths import table,apply,search
from .text import predict
from .belief import Belief
from .fold import sample,learn,intern,run
from .reuse import inputs,trial,direct
from .economy import phi

@pytest.mark.parametrize('path',[(1,),(-3,),(2,-1),(-2,1,3)])
def test_paths(path):
    x,y=table(np.random.default_rng(7),'base',path,256)
    assert np.array_equal(apply(x,path),y)
    p,score,_=search(x[:16],y[:16],'refine')
    assert score==1 and np.array_equal(apply(x[16:],p[0]),y[16:])
def test_search_failure():
    x,y=table(np.random.default_rng(0),'outside',(1,),32)
    assert search(x,y,'refine')[1]==0

@pytest.mark.parametrize('mode',['plain','one','suffix','frequency','broken'])
def test_prefix(mode):
    x=torch.tensor([[3,1,2,3,1,4,3,1]])
    z=torch.zeros(1,x.size(1),6)
    p=predict(x,z,mode)
    assert torch.allclose(p.sum(-1),torch.ones_like(x).float())
    for n in range(1,x.size(1)+1):
        q=predict(x[:,:n],z[:,n-1:n],mode,True)
        assert torch.allclose(q,p[:,n-1:n])
    if mode=='suffix':assert p[0,4,2]>p[0,4,3]

def test_tree():
    b,x,y=sample(np.random.default_rng(42),'context',768)
    tree,_=learn(b,x,y,1,'learn')
    a,_=intern(tree);c,_=intern(tree,False)
    assert len(a)<=len(c)
    assert np.allclose(run(a,b,x),run(c,b,x))
    assert np.allclose(run(a,b,x),y)
    assert not np.allclose(run(a,b,x,True),y)
def test_nonlinear():
    b,x,y=sample(np.random.default_rng(16),'continuous',768)
    t,_=learn(b,x,y,2,'learn')
    assert np.allclose(run(intern(t)[0],b,x),y)
@pytest.mark.parametrize('tag',['drift','rare','unfamiliar','frequent','independent','changing'])
def test_table(tag):
    data=inputs(np.random.default_rng(2),tag)
    ys,_,lib=trial(data,'adaptive')
    assert all(np.array_equal(y,direct(*a)) for y,a in zip(ys,data))
    if tag=='drift':assert lib.drops==1
def test_ambiguity():
    m=Belief('fixed')
    for _ in range(200):
        x=[1,1,0];m.update(x,1,m.predict(x))
    assert np.isclose(m.predict([0,1,1]),.5)
def test_phi():
    a=np.array([[1.,-1,1]])
    assert phi(a).tolist()==[[1,-1,1,-1,1,-1]]
