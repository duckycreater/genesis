"""Public, deterministic distributions. No fitted parameters, paths or evaluation records."""
import numpy as np
SEEDS=(701,709,719)
FAMILIES=('dot','sum')
SIZES=(4,8,16,32,64)
ENC=('same','permute','sign','affine','rotation','common','layout','embed','compose','loss','unpaired','noisy')
REL=('related','partial','unrelated')

def phi(x):
    i,j=np.triu_indices(x.shape[1])
    return np.column_stack([np.ones(len(x)),x,x[:,i]*x[:,j]])

def grammar(x,f):
    a,b=x[:,:3],x[:,3:6]
    if f=='dot':
        return np.column_stack([(a*a).sum(1),(a*b).sum(1),(b*b).sum(1),np.ones(len(x))])
    u=a.sum(1);v=b.sum(1)
    return np.column_stack([u,v,u*v,np.ones(len(x))])

def sample(rng,f,rel,x):
    # Independent coefficients and outputs. No stored source function.
    h=grammar(x,f)@rng.normal(size=4)
    extra=phi(x)@rng.normal(size=28)/3
    return {'related':h,'partial':h+.35*extra,'unrelated':extra}[rel]

def source(seed,f):
    rng=np.random.default_rng([seed,617])
    for _ in range(10):
        x=rng.normal(size=(96,6))
        yield x,sample(rng,f,'related',x)

def encode(rng,name,x):
    a=np.eye(6);b=np.zeros(6)
    if name=='permute':a=a[:,rng.permutation(6)]
    if name=='sign':a=np.diag(rng.choice([-1,1],6))
    if name in ['affine','noisy']:
        a=np.linalg.qr(rng.normal(size=(6,6)))[0]*np.linspace(.5,2,6)
        b=rng.normal(size=6)
    if name in ['rotation','unpaired']:a=np.linalg.qr(rng.normal(size=(6,6)))[0]
    if name=='common':a=np.kron(np.eye(2),np.linalg.qr(rng.normal(size=(3,3)))[0])
    if name=='layout':a=a[:,[0,3,1,4,2,5]]
    if name=='compose':a=np.kron(np.array([[1.,1.],[1.,-1.]]),np.eye(3))
    if name=='embed':a=np.linalg.qr(rng.normal(size=(9,6)))[0].T
    if name=='loss':a=a[:,:4]
    z=x@a+b
    return z if name!='noisy' else z+rng.normal(scale=.04,size=z.shape)

def target(seed,f,rel,ep,name):
    # Matched latent task across representation interventions.
    key=[seed,941,FAMILIES.index(f),REL.index(rel),ep]
    rng=np.random.default_rng(key)
    x=rng.normal(size=(12+64+256,6))
    y=sample(rng,f,rel,x)
    z=encode(np.random.default_rng(key+[ENC.index(name)]),name,x)
    anchors=(z[:12],x[:12]) if name!='unpaired' else (z[:0],x[:0])
    return anchors,z[12:76],y[12:76],z[76:],y[76:]
