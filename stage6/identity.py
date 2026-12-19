"""E63 and E64. No mapping is passed to the decision rules."""
from .acquire import *
from .world import SEEDS,FAMILIES,phi,target
import pandas as pd
from sklearn.tree import DecisionTreeRegressor

def signatures(seed):
    rng=np.random.default_rng([seed,631])
    rows=[];labels=[]
    for ep in range(32):
        a,b,c,d,e,f=rng.permutation(6)
        bits=(np.arange(64)[:,None]>>np.arange(6))&1
        x,y,z=bits[:,[a,b,c]].T
        h=x^y;g=h&z
        rare=g.copy();rare[rng.integers(64)]^=1
        cases=[('rewritten',((1-x)&y | x&(1-y))&z,False),
               ('order',z&(y^x),False),('duplicate',g.copy(),True),
               ('shared',h|z,False),('rare',rare,True),
               ('context',g^bits[:,d],True),('partial',np.where(bits[:,e],g,bits[:,f]),False)]
        order=rng.permutation(64)
        for name,w,same in cases:
            truth=np.array_equal(w,g)
            for n in (2,8,32,64):
                j=order[:n]
                for method,match in [('surface',same),('behavior',np.array_equal(w[j],g[j]))]:
                    rows.append(dict(seed=seed,ep=ep,case=name,n=n,method=method,equivalent=truth,merged=match,
                        false_merge=match and not truth,miss=truth and not match,agreement=np.mean(w==g)))
        # Binary operation, both operands and output in a newly renamed alphabet.
        perm=rng.permutation(8)
        u,v=np.indices((8,8));op=rng.integers(0,8,(8,8))
        # Rows ordered by observed names. Query order provides no key to the mapping.
        gold=np.empty_like(op);gold[perm[u],perm[v]]=perm[op]
        ids=rng.permutation(8)
        for n in [0,2,4,8]:
            co=list(zip(ids[:n],perm[ids[:n]]))
            pairs=dict(co);inv={j:i for i,j in co}
            p=np.array([[pairs.get(op[inv[i],inv[j]],-1) if i in inv and j in inv else -1 for j in range(8)] for i in range(8)])
            labels.append(dict(seed=seed,ep=ep,n=n,frozen=np.mean(op==gold),covered=np.mean(p>=0),
                correct=np.mean(p==gold),wrong=np.mean((p>=0)&(p!=gold))))
    return rows,labels
def folding(root):
    out=[]
    for seed in SEEDS:
        for f in FAMILIES:
            with np.load(root.parent/'source'/f'{f}-{seed}.npz') as bank:
                u=bank['U'];w=bank['W']
            rng=np.random.default_rng([seed,641])
            q=np.linalg.qr(rng.normal(size=(4,4)))[0]
            for ep in range(4):
                _,x,y,z,g=target(seed,f,'related',ep,'same')
                for n in (8,32,64):
                    xx=phi(x[:n]);zz=phi(z)
                    for method in ('model_tree','span','gauge','scrambled','bank'):
                        t=clock()
                        if method=='model_tree':
                            tree=DecisionTreeRegressor(max_depth=2,min_samples_leaf=4,random_state=0).fit(x[:n],y[:n])
                            ix=tree.apply(x[:n]);iz=tree.apply(z);p=np.empty(len(z))
                            # Local linear regression per leaf.
                            for j in np.unique(ix):
                                a=ix==j;b=iz==j
                                p[b]=zz[b,:7]@np.linalg.lstsq(xx[a,:7],y[:n][a],rcond=None)[0]
                        else:
                            v={'span':u,'gauge':u@q,'scrambled':np.roll(u,5,0),'bank':w}[method]
                            p=zz@v@np.linalg.lstsq(xx@v,y[:n],rcond=1e-10)[0]
                        dt=clock()-t
                        out.append(dict(seed=seed,family=f,ep=ep,n=n,method=method,ns=dt,error=np.sqrt(np.mean((g-p)**2))/g.std()))
            # Exact common-subexpression elimination for the same ten source outputs.
            a=rng.normal(size=(256,6));ref=phi(a)@w
            for mode in ['separate','cse','factored']:
                for trial in range(15):
                    t=clock()
                    if mode=='separate':p=np.column_stack([phi(a)@c for c in w.T])
                    elif mode=='cse':p=phi(a)@w
                    else:p=phi(a)@u@(u.T@w)
                    elapsed=clock()-t
                    assert np.allclose(p,ref,atol=1e-8)
                    yield dict(seed=seed,family=f,method=mode,trial=trial,ns=elapsed)
    pd.DataFrame(out).to_csv(root/'controls.csv',index=False)

def main(root):
    t=clock();root.mkdir(parents=True);r=[];l=[]
    for seed in SEEDS:
        a,b=signatures(seed);r+=a;l+=b
    for name,v in [('signature',r),('symbols',l),('cse',list(folding(root)))]:
        pd.DataFrame(v).to_csv(root/(name+'.csv'),index=False)
    (root/'meta.json').write_text(json.dumps(dict(seconds=(clock()-t)*1e-9,revision=rev())))
if __name__=='__main__':
    with threadpool_limits(1):main(Path(sys.argv[1]))
