"""E61, E62, E64, E67. Input to a predictor is measured features, landmark pairs and support only."""
from .world import *
from .acquire import digest,rev,clock,Path,sys,json,least,threadpool_limits
import pandas as pd
from sklearn.tree import DecisionTreeRegressor
METHODS=('raw','fresh','fixed','frozen','procrustes','span','disrupt','tune','single','gate','tree','pooled')
LEARNED={'frozen','procrustes','span','disrupt','tune','single','gate'}

def align(pairs,method):
    z,x=pairs;d=z.shape[1]
    if method in ('raw','frozen','tree') or not len(z):
        width=d if method in ('raw','tree') else 6
        return np.eye(d,width),np.zeros(width),0
    if method=='procrustes':
        u,_,v=np.linalg.svd((z-z.mean(0)).T@(x-x.mean(0)),full_matrices=False)
        a=u@v
        return a,x.mean(0)-z.mean(0)@a,2*len(z)*d*6+least(d,6)
    m=np.linalg.lstsq(np.column_stack([z,np.ones(len(z))]),x,rcond=1e-10)[0]
    return m[:-1],m[-1],least(len(z),d+1)+10*len(z)*(d+1)

def solve(a,b):return np.linalg.lstsq(a,b,rcond=1e-10)[0]
def relative(pred,y):return float(np.sqrt(np.mean((pred-y)**2))/max(y.std(),1e-12))
def features(x,method,f):
    if method=='fixed':return grammar(x,f)
    if method=='pooled':return np.column_stack([grammar(x,'dot'),grammar(x,'sum')[:,:3]])
    return phi(x)

def evaluate(method,bank,f,pairs,x,y,q):
    n=len(x);v=0;decision='none'
    start=clock()
    if method=='tree':
        model=DecisionTreeRegressor(max_depth=6,random_state=1).fit(x,y)
        mid=clock();pred=model.predict(q);end=clock()
        return pred,mid-start,0,end-mid,0,-1,model.tree_.node_count*40,decision
    a,b,ops=align(pairs,method)
    z=features(x@a+b,method,f)
    d=z.shape[1]
    ops+=(n+len(q))*(2*a.size+a.shape[1]+(d-a.shape[1]-1 if d>=10 else 24))
    if method in ('span','frozen','procrustes','disrupt','gate'):
        u=bank['U']
        if method=='disrupt':u=np.roll(u,5,axis=0)
        h=z@u;ops+=2*n*u.size
        if method=='gate' and n>=8:
            t=clock();pilot=solve(h[:-4],y[:-4])
            decision='accept' if relative(h[-4:]@pilot,y[-4:])<=.01 else 'reject'
            v=clock()-t;ops+=least(n-4,u.shape[1])+8*u.shape[1]
        if decision=='reject':w=solve(z,y);ops+=least(n,d)
        else:w=u@solve(h,y);ops+=least(n,u.shape[1])+2*u.size
    elif method=='tune':
        base=bank['W'].mean(axis=1)
        w=base+solve(z,y-z@base);ops+=least(n,d)+2*n*d+bank['W'].size
    elif method=='single':
        # Hard assignment to the best single source module after fitting offset and scale.
        s=bank['W'];p=z@s
        t=p-p.mean(0);alpha=t.T@(y-y.mean())/np.maximum((t*t).sum(0),1e-12)
        intercept=y.mean()-p.mean(0)*alpha
        j=np.square(p*alpha+intercept-y[:,None]).sum(0).argmin()
        w=s[:,j]*alpha[j];w[0]+=intercept[j]
        ops+=2*n*s.size+12*p.size
    else:w=solve(z,y);ops+=least(n,d)
    mid=clock()
    pred=features(q@a+b,method,f)@w
    end=clock();ops+=2*d*len(q)
    return pred,mid-start-v,v,end-mid,0,ops,w.nbytes+a.nbytes+b.nbytes,decision

def main(root):
    start=clock();root.mkdir(parents=True);rows=[]
    src=root.parent/'source'
    meta=json.loads((src/'meta.json').read_text())
    # Load each frozen source artifact once. All adaptation results are discarded between episodes.
    for r in meta['records']:
        seed,f=r['seed'],r['family']
        file=src/f'{f}-{seed}.npz'
        assert digest(file)==r['sha']
        with np.load(file) as h:bank=dict(h)
        rng=np.random.default_rng([seed,377])
        for rel in REL:
            for ep in range(4):
                for name in ENC:
                    pairs,x,y,q,g=target(seed,f,rel,ep,name)
                    for n in SIZES:
                        for method in rng.permutation(METHODS):
                            pred,adapt,check,exe,_,ops,size,decision=evaluate(method,bank,f,pairs,x[:n],y[:n],q)
                            err=relative(pred,g)
                            assert np.isfinite(err)
                            t=clock();del pred;maintain=clock()-t
                            pre=r['ns'] if method in LEARNED else 0
                            rows.append(dict(seed=seed,family=f,rel=rel,ep=ep,encoding=name,n=n,landmarks=len(pairs[0]),
                                method=method,nrmse=err,hit=err<=.01,decision=decision,pre_ns=pre,adapt_ns=adapt,
                                check_ns=check,exec_ns=exe,maintenance_ns=maintain,ops=ops,
                                source_ops=r['ops'] if pre else 0,bytes=size,prior_bytes=(r['bank_bytes'] if method in ('single','tune') else r['bytes']) if pre else 0))
        print(seed,f,len(rows),flush=True)
    d=pd.DataFrame(rows);d.to_csv(root/'raw.csv',index=False)
    keys=['seed','family','rel','ep','encoding','method']
    d['ns']=d.adapt_ns+d.check_ns+d.exec_ns+d.maintenance_ns
    first=d[d.hit].groupby(keys).first().reset_index()
    out=d[keys].drop_duplicates().merge(first,on=keys,how='left')
    out.to_csv(root/'first.csv',index=False)
    (root/'meta.json').write_text(json.dumps(dict(seconds=(clock()-start)*1e-9,revision=rev())))
if __name__=='__main__':
    with threadpool_limits(1):main(Path(sys.argv[1]))
