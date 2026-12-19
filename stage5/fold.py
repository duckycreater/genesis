"""E52/53. Conditional polynomial induction and exact subtree interning."""
from time import perf_counter as now
from pathlib import Path
import sys,json
import numpy as np
import pandas as pd
from sklearn.neural_network import MLPRegressor
from threadpoolctl import threadpool_limits

def target(name,b,x):
    a,c,d,e,f,g=b.T
    # Hidden generators. No coefficients or graph are given to the learner.
    inner=np.where(e,1.5*x+.25,-x+.1)
    return dict(reverse=-1.2*x+.4,erase=np.where(d,x,0.),conditional=inner,
        order=np.where(c,2*(x+.3),2*x+.3),continuous=.31*x*x+.7*x-.8,
        nested=np.where(a,np.where(c,inner,-.6),np.where(d,inner,.9)),
        context=np.where(f^g,inner,-x),outside=np.sin(5*x))[name]

def poly(x,k):
    return np.column_stack([x**i for i in range(k+1)])
def learn(b,x,y,k,policy):
    z=poly(x,k);cost=0
    def fit(mask):
        nonlocal cost
        cost+=1
        w=np.linalg.lstsq(z[mask],y[mask],rcond=None)[0]
        return np.square(z[mask]@w-y[mask]).sum(),tuple(np.round(w,9))
    def split(mask,cols):
        error,w=fit(mask)
        if error<1e-14 or not cols or policy=='flat':return (-1,w)
        options=[]
        for j in cols:
            m=mask&b[:,j];n=mask&~b[:,j]
            if min(m.sum(),n.sum())>=4:
                options.append((fit(n)[0]+fit(m)[0],j))
                if policy=='fixed':break
        if not options:return (-1,w)
        j=min(options)[1];left=[i for i in cols if i!=j]
        return (j,split(mask&~b[:,j],left),split(mask&b[:,j],left))
    tree=split(np.ones(len(y),bool),list(range(6)))
    return tree,cost

def intern(t,share=True):
    ids={};rows=[];hits=[]
    def add(u):
        if share and u in ids:
            hits[ids[u]]+=1
            return ids[u]
        row=u if u[0]<0 else (u[0],add(u[1]),add(u[2]))
        ids[u]=len(rows);rows.append(row);hits.append(1)
        return len(rows)-1
    add(t)
    return rows,hits
def run(rows,b,x,disrupt=False):
    # Compute every node on the batch for matched disruption work.
    out=[]
    for row in rows:
        j=row[0]
        if j<0:v=poly(x,len(row[1])-1)@row[1]
        else:
            l,r=row[1:]
            if disrupt:l,r=r,l
            v=np.where(b[:,j],out[r],out[l])
        out.append(v)
    return out[-1]

def sample(rng,name,n):
    b=rng.integers(2,size=(n,6)).astype(bool)
    x=rng.uniform(-1,1,n)
    return b,x,target(name,b,x)
def main(root):
    start=now();root.mkdir(parents=True);out=[];structures={}
    for seed in (601,607,613):
        rng=np.random.default_rng(seed)
        for name in ['reverse','erase','conditional','order','continuous','nested','context','outside']:
            b,x,y=sample(rng,name,768)
            c,v,u=sample(rng,name,128)
            q,z,g=sample(rng,name,1024)
            for mode in ['flat','fixed','learn','adaptive','dense']:
                tick=now();cost=0;reject=False;degree=1;reuse=0
                if mode=='dense':
                    net=MLPRegressor((32,32),activation='relu',solver='adam',max_iter=300,random_state=seed)
                    net.fit(np.column_stack([b,x]),y)
                    params=sum(a.size for a in net.coefs_+net.intercepts_)
                    variants=['dense']
                else:
                    tree,cost=learn(b,x,y,1,mode)
                    rows,hits=intern(tree)
                    if mode=='adaptive' and np.max(abs(run(rows,c,v)-u))>1e-5:
                        degree=2
                        tree,w=learn(b,x,y,2,mode);cost+=w
                        rows,hits=intern(tree)
                        reject=np.max(abs(run(rows,c,v)-u))>1e-5
                    variants=[mode]
                    if mode=='adaptive':
                        structures[f'{seed}_{name}']=rows
                        variants+=['unshared','disrupt','permuted','mapped']
                build=now()-tick
                for variant in variants:
                    if mode!='dense':
                        rows,hits=intern(tree,variant!='unshared')
                        reuse=sum(h-1 for h,r in zip(hits,rows) if r[0]>=0)
                        # Fixed-width portable encoding. One operation byte, two 32-bit indices or f64 coefficients.
                        size=sum(9 if r[0]>=0 else 1+8*len(r[1]) for r in rows)
                        params=len(rows)
                    else:size=params*8
                    inp=q[:,::-1] if variant in ('permuted','mapped') else q
                    tick=now()
                    for _ in range(5):
                        if mode=='dense':pred=net.predict(np.column_stack([inp,z]))
                        else:pred=run(rows,inp[:,::-1] if variant=='mapped' else inp,z,variant=='disrupt')
                    elapsed=(now()-tick)/5
                    out.append(dict(seed=seed,task=name,method=variant,degree=degree,ls_fits=cost,units=params,
                        bytes=size,reuse=reuse,reject=reject,build_ms=build*1e3,exec_us=elapsed*1e6,
                        acc=np.mean(abs(pred-g)<1e-5),rmse=np.mean((pred-g)**2)**.5))
    pd.DataFrame(out).to_csv(root/'fold.csv',index=False)
    (root/'dag.json').write_text(json.dumps(structures))
    (root/'meta.json').write_text(json.dumps(dict(seconds=now()-start)))
if __name__=='__main__':
    with threadpool_limits(1):main(Path(sys.argv[1]))
