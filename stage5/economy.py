"""E57. Online logistic adaptation, Reptile, correlation library and elimination."""
import time,json,sys,itertools
from pathlib import Path
import numpy as np,pandas as pd
from threadpoolctl import threadpool_limits
tick=time.perf_counter_ns

def phi(x):
    i,j=np.triu_indices(x.shape[1],1)
    return np.column_stack((x,x[:,i]*x[:,j]))
def step(w,x,y):
    return w+.18*x*y/(1+np.exp(np.clip(y*(x@w),-40,40)))
def prepare(method,src,seed):
    t=tick();rng=np.random.default_rng(seed)
    w=rng.normal(0,.03,src[0][0].shape[1]);hist=np.zeros(2*len(w));fl=0
    for x,y in src:
        if method=='scratch':break
        if method in ('library','refine'):
            a=y@x;hist[np.argmax(np.r_[a,-a])]+=1;fl+=2*x.size
        else:
            v=w.copy()
            for a,b in zip(x,y):v=step(v,a,b)
            fl+=4*x.size
            if method=='reptile':
                w+=.25*(v-w);fl+=3*len(w)
            else:w=v
    return (hist if method in ('library','refine') else w),fl,tick()-t

def adapt(method,base,x,y,query,old):
    t=tick();w=base.copy()
    if method in ('library','refine'):
        w+=.01
        if method=='library':w[base==0]=0
    elapsed=tick()-t;fl=0
    for n in range(len(x)+1):
        if n in (0,1,2,4,8,16,32,64):
            t=tick()
            if method in ('library','refine'):
                h=w.argmax();j=h%query.shape[1];sign=1 if j==h else -1
                pred=query[:,j]*sign;ret=old[:,j]*sign;ef=2*len(query)
            else:
                pred=np.sign(query@w);ret=np.sign(old@w);ef=4*query.size
            val=tick()-t
            yield n,pred,ret,elapsed,fl,val,ef
        if n==len(x):break
        t=tick()
        if method in ('library','refine'):
            a=x[n]*y[n];w*=np.where(np.r_[a,-a]>0,1.,.01);fl+=3*x.shape[1]
        elif method!='shared':w=step(w,x[n],y[n]);fl+=4*x.shape[1]
        elapsed+=tick()-t
def main(root):
    start=tick();root.mkdir(parents=True);out=[]
    for seed in (601,607,613):
        rng=np.random.default_rng(seed)
        # Twelve bits give 4096 patterns, sampled without replacement in each episode.
        for ep in range(12):
            raw=2*((rng.permutation(4096)[:1088,None]>>np.arange(12))&1)-1.
            t=tick();z=phi(raw);feature=tick()-t
            # Eight related source tasks, target + two disjoint assessment sets.
            h=int(rng.integers(12));alt=(h+1)%12
            source=[h,h,alt,h,h,alt,h,h]
            src=[(z[i*64:(i+1)*64],z[i*64:(i+1)*64,j]) for i,j in enumerate(source)]
            x=z[512:576];q=z[576:832];old=z[832:]
            for method in ['scratch','shared','finetune','reptile','library','refine']:
                base,pf,pre=prepare(method,src,seed+ep)
                for task,j,sign in [('related',h,1),('inverted',h,-1),('unrelated',12+ep,1)]:
                    for n,p,v,ns,f,vs,ef in adapt(method,base,x,x[:,j]*sign,q,old):
                        # Charge the same dense feature generation for the full trial, including assessment.
                        out.append(dict(seed=seed,episode=ep,task=task,method=method,n=n,acc=(p==q[:,j]*sign).mean(),
                            retention=(v==old[:,h]).mean(),source_ns=pre,adapt_ns=ns,feature_ns=feature,eval_ns=vs,
                            total_ns=feature+pre+ns+vs,products=z.shape[0]*66+pf+f+ef,source_products=pf,
                            state_bytes=base.nbytes,source_examples=0 if method=='scratch' else 512))
    pd.DataFrame(out).to_csv(root/'curve.csv',index=False)
    (root/'meta.json').write_text(json.dumps(dict(seconds=(tick()-start)/1e9)))
if __name__=='__main__':
    with threadpool_limits(1):main(Path(sys.argv[1]))
