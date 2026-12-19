"""E51. A path follows the other occurrence of a symbol, then moves by a signed offset."""
from time import perf_counter as now
from pathlib import Path
import sys,json,itertools
from collections import Counter
import numpy as np
import pandas as pd
offsets=(1,-1,2,-2,3,-3)
cases={'base':(1,), 'reverse':(-1,), 'layout':(3,), 'delimiter':(1,), 'keys':(1,), 'values':(1,),
       'distractor':(1,), 'joint':(-3,), 'two':(2,-1),'three':(-2,1,3),
       'conflict':(2,-1),'missing':(2,-1),'outside':(1,)}
def table(rng,tag,path,n):
    # Four six-position records. Five slots per record plus an inert delimiter.
    x=rng.integers(84,106,(n,4,6))
    x[:,:,5]=119 if tag not in ['delimiter','joint'] else 120
    keys=rng.integers(2,18,(n,4))+(16 if tag in ['keys','joint'] else 0)
    vals=rng.integers(34,50,(n,4))+(16 if tag in ['values','joint'] else 0)
    # Distinct keys and values within a row.
    for a in (keys,vals):
        while True:
            bad=(np.diff(np.sort(a),axis=1)==0).any(1)
            if not bad.any():break
            a[bad]=rng.integers(0,16,(bad.sum(),4))+(2 if a is keys else 34)+(16 if (tag=='joint' or tag==('keys' if a is keys else 'values')) else 0)
    perm=rng.random((n,4)).argsort(1)
    row=np.arange(n)
    for j in range(4):
        d=path[min(j,len(path)-1)]
        u=rng.integers(max(0,-d),min(5,5-d),n)
        x[row,perm[:,j],u]=keys[:,j]
        x[row,perm[:,j],u+d]=keys[:,j+1] if j<len(path)-1 else vals[:,j]
    if tag=='distractor':
        x[row,perm[:,3],0]=keys[:,0]
    if tag=='outside':vals[:,0]=106+vals[:,0]%10
    return np.column_stack([x.reshape(n,24),keys[:,0]]),vals[:,len(path)-1].copy()

def batch(rng,tag,path,n):
    x,y=table(rng,tag,path,2*n)
    return np.column_stack([x[:n],y[:n],x[n:]]),y[n:,None]
def episodes(c,seed):
    rng=np.random.default_rng(seed)
    n=c['steps']*c['batch']
    train=[batch(rng,'base',(d,),n//4) for d in offsets[:4]]
    order=rng.permutation(n)
    return tuple(np.concatenate(z)[order] for z in zip(*train)),{k:batch(rng,k,p,256) for k,p in cases.items() if k not in ('conflict','missing')}

def advance(x,idx,d):
    r=np.arange(len(x))
    m=(x[:,:24]==x[r,idx,None])&(np.arange(24)!=idx[:,None])
    j=23-m[:,::-1].argmax(1)+d
    return np.where((idx>=0)&m.any(1)&(j>=0)&(j<24),j,-1)
def apply(x,path):
    idx=np.full(len(x),24)
    for d in path:idx=advance(x,idx,d)
    return np.where(idx<0,-1,x[np.arange(len(x)),idx])
def search(x,y,method):
    if not len(x) or method=='dictionary':return [(1,)],0,0
    candidates=[];front=[((),np.full(len(y),24))]
    work=0
    for depth in range(1 if method=='finite' else 3):
        nxt=[];seen=set()
        for path,index in front:
            for d in offsets:
                j=advance(x,index,d);work+=1
                out=np.where(j<0,-1,x[np.arange(len(y)),j])
                hits=int((out==y).sum())
                if method=='refine' and j.tobytes() in seen:continue
                seen.add(j.tobytes())
                p=path+(d,)
                candidates.append((hits,-len(p),p))
                if (j>=0).any():
                    # Prefer prefixes with many possible onward matches.
                    possible=((x[:,:24]==out[:,None]).sum(1)>1).sum()
                    nxt.append((int(possible),p,j))
        front=[(p,j) for _,p,j in sorted(nxt,key=lambda v:-v[0])[:(258 if method=='oracle_search' else 8)]]
        if max(candidates)[0]==len(y) and method!='oracle_search':break
    best=max(candidates)[:2]
    return [p for h,k,p in candidates if (h,k)==best],best[0]/len(y),work

def vote(x,paths):
    vals=np.stack([apply(x,p) for p in paths])
    # First program is the point estimate. Confidence measures agreement with that prediction.
    return vals[0],(vals==vals[0]).mean(0)
def main(root):
    t=now();root.mkdir(parents=True)
    rows=[]
    for seed in (601,607,613):
        rng=np.random.default_rng(seed+3000)
        for tag,path in cases.items():
            for episode in range(6):
                x,y=table(rng,tag,path,80)
                a,b=x[16:],y[16:]
                if tag=='conflict':y[:16:3]=rng.integers(106,116,6)
                if tag=='missing':y[:16:2]=-1
                for n in [0,1,2,4,8,16]:
                    keep=y[:n]>=0
                    for method in ['dictionary','finite','beam','refine']+(['oracle_search'] if n==16 and episode==0 else []):
                        tick=now()
                        progs,s,w=search(x[:n][keep],y[:n][keep],method)
                        fit=now()-tick
                        tick=now();out,p=vote(a,progs);dt=now()-tick
                        ok=out==b
                        if method=='dictionary':s=1.
                        confidence=p*s*(out>=0)
                        accept=confidence>=.75
                        rows.append(dict(seed=seed,task=tag,episode=episode,n=n,seen=keep.sum(),method=method,
                            path=str(progs[0]),ties=len(progs),work=w,fit_us=fit*1e6,exec_us=dt*1e6,accuracy=ok.mean(),
                            coverage=accept.mean(),bad_accept=(accept&~ok).mean(),brier=np.mean((ok-confidence)**2)))
    pd.DataFrame(rows).to_csv(root/'paths.csv',index=False)
    print(len(rows),now()-t)
    (root/'meta.json').write_text(json.dumps(dict(seconds=now()-t)))
if __name__=='__main__':main(Path(sys.argv[1]))
