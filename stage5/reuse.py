"""E54. Online reuse from observable traces, with complete finite-domain verification."""
from time import perf_counter_ns as clock
from pathlib import Path
from collections import Counter
import sys,json,pickle
import numpy as np
import pandas as pd

def direct(ops,seq,x):
    for u in seq:x=ops[u][x]
    return x

class Library:
    def __init__(self,mode):
        self.mode=mode;self.tab={};self.age={};self.count=Counter();self.last=None
        self.cost=Counter();self.fits=self.drops=self.hits=self.peak=0
        self.trace=[]
    def call(self,ops,seq,x,i):
        t=clock()
        # Immutable table identity is an explicit provider contract.
        if self.last is not ops:
            self.drops+=len(self.tab);self.tab.clear();self.age.clear();self.count.clear();self.last=ops
        if i%16==0:
            for p in list(self.age):
                if i-self.age[p]>16:
                    del self.tab[p],self.age[p];self.drops+=1
            self.count.clear()
        self.cost['maintenance']+=clock()-t
        t=clock()
        opts=[seq] if self.mode=='whole' else [seq[:j] for j in (8,6,4,2)]
        self.count.update(opts)
        # Estimate at least four further uses after four hits per epoch.
        candidates=[p for p in opts if self.count[p]>=4 and p not in self.tab and 4*(len(p)-1)>len(p)]
        self.cost['discovery']+=clock()-t
        t=clock()
        chosen=next((p for p in opts if p in self.tab),())
        promote=next((p for p in candidates if len(p)>len(chosen)),())
        self.cost['selection']+=clock()-t
        if promote:
            t=clock()
            f=direct(ops,promote,np.arange(256))
            self.cost['discovery']+=clock()-t
            t=clock()
            # Verify by right-to-left substitution on the complete domain.
            v=ops[promote[-1]]
            for u in reversed(promote[:-1]):v=v[ops[u]]
            if not np.array_equal(v,f):raise ValueError('bad composition')
            self.cost['verification']+=clock()-t
            t=clock()
            self.tab[promote]=f.copy();chosen=promote
            self.peak=max(self.peak,len(self.tab)*f.nbytes)
            self.trace.append((i,chosen));self.fits+=1
            self.cost['storage']+=clock()-t
        t=clock()
        if chosen:
            self.hits+=1;self.age[chosen]=i;x=self.tab[chosen][x];seq=seq[len(chosen):]
        y=direct(ops,seq,x)
        self.cost['execution']+=clock()-t
        return y

def inputs(rng,tag,n=128):
    def ops():return tuple(rng.integers(0,256,256,dtype=np.int32) for _ in range(12))
    a,b=ops(),ops()
    seq=rng.integers(0,12,(n,8))
    if tag in ['frequent','drift','unannounced']:seq[:]=seq[0]
    if tag=='rare':seq[::12]=seq[0]
    if tag=='changing':
        for i in range(0,n,8):seq[i:i+8]=seq[i]
    if tag=='unfamiliar':seq[:,:6]=seq[0,:6]
    return [(b if tag in ('drift','unannounced') and i>=n//2 else a,tuple(map(int,s)),rng.integers(0,256,1024)) for i,s in enumerate(seq)]
def trial(data,mode,hidden=False):
    results=[];times=[]
    t=clock();lib=Library(mode) if mode!='direct' else None
    for i,(a,s,x) in enumerate(data):
        if hidden and lib:lib.last=a # deliberately remove the version signal
        y=direct(a,s,x) if lib is None else lib.call(a,s,x,i)
        results.append(y);times.append(clock()-t)
    return results,times,lib
def main(root):
    start=clock();root.mkdir(parents=True);runs=[];curves=[];examples={}
    for seed in (601,607,613):
        rng=np.random.default_rng(seed)
        for tag in ['frequent','rare','independent','changing','unfamiliar','drift','unannounced']:
            data=inputs(rng,tag)
            ref=[direct(*a) for a in data]
            for repeat in range(9):
                for mode in rng.permutation(['direct','whole','adaptive']):
                    out,times,lib=trial(data,mode,tag=='unannounced')
                    n=sum(np.array_equal(v,w) for v,w in zip(out,ref))
                    if tag!='unannounced':assert n==128
                    key=dict(seed=seed,task=tag,repeat=repeat,method=mode)
                    cost=lib.cost if lib else Counter(execution=times[-1])
                    runs.append(dict(**key,total_us=times[-1]/1000,correct=n,us_correct=times[-1]/1000/n,
                        fits=lib.fits if lib else 0,hits=lib.hits if lib else 0,drops=lib.drops if lib else 0,
                        peak_maps=lib.peak if lib else 0,final_bytes=len(pickle.dumps((lib.tab,lib.age,lib.count))) if lib else 0,
                        overhead=(times[-1]-sum(cost.values()))/1000,
                        **{k:cost[k]/1000 for k in ['discovery','selection','storage','execution','maintenance','verification']}))
                    for i,t in enumerate(times):curves.append(dict(**key,uses=i+1,us=t/1000))
                    if lib and repeat==0:examples[f'{seed}_{tag}_{mode}']=lib.trace
    pd.DataFrame(runs).to_csv(root/'cost.csv',index=False)
    pd.DataFrame(curves).to_csv(root/'curves.csv',index=False)
    (root/'programs.json').write_text(json.dumps(examples))
    (root/'meta.json').write_text(json.dumps(dict(seconds=(clock()-start)/1e9)))
if __name__=='__main__':main(Path(sys.argv[1]))
