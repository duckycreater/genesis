"""Passive predictive quotient versus exact L* on aliased binary observations."""
from collections import deque,Counter
from itertools import product
from functools import lru_cache
from pathlib import Path
import numpy as np,pandas as pd,sys,time,json,subprocess
alphabet=('0','1')
def words(n):
    return [''.join(w) for k in range(n+1) for w in product(alphabet,repeat=k)]
def simulate(machine,w):
    table,y=machine
    s=0
    for a in w:s=table[s,int(a)]
    return int(y[s])

def mismatch(a,b):
    # Exact equivalence over reachable joint states. Only active learning and post-fit scoring use this.
    q=deque([(0,0,'')]);seen={(0,0)}
    while q:
        i,j,p=q.popleft()
        if a[1][i]!=b[1][j]:return p
        for x in range(2):
            ij=(a[0][i,x],b[0][j,x])
            if ij not in seen:
                seen.add(ij);q.append((*ij,p+str(x)))
    return None

def active(machine):
    ask=lru_cache(None)(lambda p:simulate(machine,p))
    S=[''];E=[''];eq=0
    def row(p):return tuple(ask(p+e) for e in E)
    while True:
        index={};diff=None
        for p in S:
            value=row(p)
            if value not in index:index[value]=p
            else:
                u=index[value]
                for a in alphabet:
                    if row(p+a)!=row(u+a):
                        diff=a+next(e for e in E if ask(p+a+e)!=ask(u+a+e))
                        break
            if diff:break
        if diff:E.append(diff);continue
        new=next((p+a for p in S for a in alphabet if row(p+a) not in index),None)
        if new is not None:S.append(new);continue
        ids={z:i for i,z in enumerate(index)}
        hyp=(np.array([[ids[row(p+a)] for a in alphabet] for p in index.values()]),np.array([r[0] for r in index]))
        eq+=1
        w=mismatch(machine,hyp)
        if w is None:return hyp,ask.cache_info().currsize,eq
        for n in range(len(w)+1):
            if w[:n] not in S:S.append(w[:n])

def quotient(data,k):
    # Merge seen histories with identical output tests. Incomplete rows use a shorter suffix.
    tests=words(k)
    rows={p:tuple(data[p+e] for e in tests) for p in data if all(p+e in data for e in tests)}
    ids={s:i for i,s in enumerate(dict.fromkeys(rows.values()))}
    hist={p:ids[r] for p,r in rows.items()}
    edges=[[Counter(),Counter()] for s in ids]
    for p,i in hist.items():
        for a in alphabet:
            if p+a in hist:edges[i][int(a)][hist[p+a]]+=1
    missing=conflicts=0;trans=[]
    for i,ab in enumerate(edges):
        missing+=sum(not c for c in ab)
        conflicts+=sum(len(c)>1 for c in ab)
        trans.append([c.most_common(1)[0][0] if c else i for c in ab])
    return (np.array(trans),np.array([r[0] for r in ids])),missing,conflicts

def choose(data,depth):
    candidates=[]
    for k in range(min(5,depth)):
        m,dead,conf=quotient(data,k)
        wrong=sum(simulate(m,p)!=v for p,v in data.items())
        candidates.append((wrong,len(m[1]),k,dead,conf,m))
    return min(candidates,key=lambda z:z[:3])

def system(kind,n,seed):
    rng=np.random.default_rng(seed)
    y=rng.permutation(np.arange(n)%2)
    x=np.arange(n)
    if kind=='cycle':a=np.stack([(x+1)%n,rng.permutation(n)],1)
    if kind=='erase':a=np.stack([(x+1)%n,rng.integers(max(2,n//3),size=n)],1)
    if kind=='delayed':
        y=(x==n-1).astype(int);a=np.stack([np.minimum(x+1,n-1),x*0],1)
    if kind=='alias':
        a=np.stack([(x+1)%n,(x+2)%n],1);y=x%2
    return a,y

def evaluate(m,x,y):
    z=np.zeros(len(x),int);ok=[]
    for a,t in zip(x.T,y.T):
        z=m[0][z,a];ok.append(m[1][z]==t)
    return np.mean(ok),np.mean(ok[-1]),np.mean(np.all(ok,0)),len(np.unique(z))

def main(root):
    root.mkdir(parents=True);start=time.perf_counter()
    out=[]
    for seed in [401,409,419]:
        rng=np.random.default_rng(seed)
        for kind,n in [('cycle',6),('cycle',16),('cycle',32),('cycle',64),('erase',16),('erase',32),('delayed',16),('alias',32)]:
            target=system(kind,n,seed)
            x=rng.integers(2,size=(512,128))
            z=np.zeros(len(x),int);y=[]
            for a in x.T:z=target[0][z,a];y.append(target[1][z])
            y=np.array(y).T
            t=time.perf_counter()
            best,mq,eq=active(target)
            def record(method,d,k,m,wrong,dead,conf,queries,equivalence,t):
                fit=time.perf_counter()-t
                t=time.perf_counter()
                acc,last,path,live=evaluate(m,x,y)
                latency=time.perf_counter()-t
                out.append(dict(kind=kind,n=n,seed=seed,method=method,depth=d,k=k,states=len(m[1]),minimal=len(best[1]),
                    train_errors=wrong,missing_edges=dead,conflicts=conf,queries=queries,equivalence=equivalence,
                    exact=mismatch(target,m) is None,all_steps=acc,final=last,whole=path,live_final=live,fit_s=fit,inference_s=latency))
            record('Lstar',0,0,best,0,0,0,mq,eq,t)
            for d in [6,9,12]:
                data={p:simulate(target,p) for p in words(d)}
                for k in [0,1]:
                    t=time.perf_counter()
                    m,dead,conf=quotient(data,k)
                    record('current' if k==0 else 'one',d,k,m,sum(simulate(m,p)!=v for p,v in data.items()),dead,conf,len(data),0,t)
                t=time.perf_counter()
                wrong,_,k,dead,conf,m=choose(data,d)
                record('select',d,k,m,wrong,dead,conf,len(data),0,t)
        print(seed,time.perf_counter()-start,flush=True)
        pd.DataFrame(out).to_csv(root/'study.csv',index=False)
    (root/'meta.json').write_text(json.dumps(dict(seconds=time.perf_counter()-start,revision=subprocess.check_output(['git','rev-parse','HEAD']).decode().strip())))
if __name__=='__main__':main(Path(sys.argv[1]))
