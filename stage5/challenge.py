from .economy import *
from .fold import run,learn,intern

def prior():
    out=[]
    for seed in (601,607,613):
        rng=np.random.default_rng(seed)
        for ep in range(12):
            raw=2*((rng.permutation(4096)[:1088,None]>>np.arange(12))&1)-1.
            t=tick();z=phi(raw[512:]);feat=tick()-t
            h=int(rng.integers(12));x=z[:64];q=z[64:320];old=z[320:]
            for task,j,sign in [('related',h,1),('inverted',h,-1),('unrelated',12+ep,1)]:
                t=tick();base=np.zeros(156);setup=tick()-t
                for n,p,v,ns,f,vs,ef in adapt('refine',base,x,x[:,j]*sign,q,old):
                    out.append(dict(seed=seed,episode=ep,task=task,n=n,acc=(p==q[:,j]*sign).mean(),
                        retention=(v==old[:,h]).mean(),total_ns=feat+setup+ns+vs,products=z.shape[0]*66+f+ef))
    return out

def subgraphs(root):
    graphs=json.loads((root.parent/'fold/dag.json').read_text())
    cost=pd.read_csv(root.parent/'fold/fold.csv')
    out=[]
    for seed in (601,607,613):
        rng=np.random.default_rng(seed+9000)
        graph=graphs[f'{seed}_context']
        pre=cost.query("method=='adaptive' and task=='context' and seed==@seed").build_ms.item()
        t=tick()
        def unpack(i):
            r=graph[i]
            if r[0]<0:return (-1,tuple(r[1]))
            return (r[0],unpack(r[1]),unpack(r[2]))
        lib=[intern(unpack(i))[0] for i,r in enumerate(graph[:-1]) if r[0]>=0]
        setup=pre+(tick()-t)/1e6
        for task in ['left','right','reverse','unrelated']:
            for ep in range(16):
                x=rng.uniform(-1,1,640)
                b=rng.integers(2,size=(640,6)).astype(bool)
                h=np.where(b[:,4]^b[:,5],-x+.1 if task=='left' else 1.5*x+.25,-x)
                if task=='unrelated':h=np.where(b[:,1],.32*x-.4,-x)
                y=rng.uniform(.5,2)*h+rng.normal()
                if task=='reverse':b=b[:,::-1]
                for n in (4,8,16,32,64,128):
                    for m in ('scratch','parts'):
                        t=tick()
                        if m=='scratch':
                            tree,k=learn(b[:n],x[:n],y[:n],1,'learn')
                            rows=intern(tree)[0]
                        else:
                            best=np.inf;k=0
                            for candidate in lib:
                                v=run(candidate,b[:n],x[:n])
                                a=np.column_stack([v,np.ones(n)])
                                w=np.linalg.lstsq(a,y[:n],rcond=None)[0];k+=1
                                err=np.linalg.norm(a@w-y[:n])
                                if err<best-1e-9:best=err;rows=candidate;coef=w
                        fit=(tick()-t)/1e6;t=tick()
                        pred=run(rows,b[128:],x[128:])
                        if m=='parts':pred=pred*coef[0]+coef[1]
                        dt=(tick()-t)/1e6
                        out.append(dict(seed=seed,episode=ep,task=task,n=n,method=m,ls_fits=k,fit_ms=fit,
                            exec_ms=dt,total_ms=fit+dt+(setup if m=='parts' else 0),
                            acc=np.mean(abs(pred-y[128:])<1e-5)))
    return out
if __name__=='__main__':
    with threadpool_limits(1):
        start=tick();root=Path(sys.argv[1]);root.mkdir(parents=True)
        pd.DataFrame(prior()).to_csv(root/'prior.csv',index=False)
        pd.DataFrame(subgraphs(root)).to_csv(root/'parts.csv',index=False)
        (root/'meta.json').write_text(json.dumps(dict(seconds=(tick()-start)/1e9)))
