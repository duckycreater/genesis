"""Measured reuse of aligned finite functions. All primitive semantics are supplied."""
from pathlib import Path
import time,sys,json,itertools
import numpy as np,pandas as pd
from stage2.dictionary import exact
from train import git

def encode(rows,a):
    return rows.reshape(len(rows),-1,4)@np.array([a**3,a**2,a,1])

def compile_maps(T,ids):
    a,n=T.shape
    slot=np.full(a**4,-1,dtype=np.int32)
    slot[ids]=np.arange(len(ids))
    maps=np.tile(np.arange(n),(len(ids),1))
    for step in (3,2,1,0):
        op=(ids//(a**step))%a
        maps=T[op[:,None],maps]
    return slot,maps

def run(T,x,library=None):
    z=np.zeros(len(x),dtype=np.int64)
    if library is None:
        for op in x.T:z=T[op,z]
        return z,0
    slot,maps=library
    chosen=slot[encode(x,len(T))]
    for t,col in enumerate(chosen.T):
        hit=col>=0
        z[hit]=maps[col[hit],z[hit]]
        miss=~hit
        if miss.any():
            u=z[miss]
            for op in x[miss,t*4:t*4+4].T:u=T[op,u]
            z[miss]=u
    return z,float((chosen>=0).mean())

def median(fn,n=7):
    a=[]
    for _ in range(n):
        tick=time.perf_counter_ns();y=fn()
        a.append((time.perf_counter_ns()-tick)/1e6)
    return y,np.median(a)

def main(root):
    root.mkdir(parents=True)
    start=time.perf_counter()
    rows=[];seq=[]
    for seed in [503,509,521]:
        for k,name in [(0,'permutation'),(2,'erase'),(3,'branch'),(4,'rewrite')]:
            T=exact(k);a,n=T.shape
            r=np.random.default_rng(seed+100*k)
            words=np.array(list(itertools.product(range(a),repeat=4)))
            ordering=r.permutation(len(words));motifs=words[ordering[:16]]
            def programs(batch,blocks,uniform=False):
                if uniform:return r.integers(a,size=(batch,4*blocks))
                return motifs[r.integers(len(motifs),size=(batch,blocks))].reshape(batch,-1)
            calibration=programs(128,4)
            def fit(method):
                if method=='direct':return None
                if method=='frequent':
                    count=np.bincount(encode(calibration,a).ravel(),minlength=a**4)
                    ids=np.argsort(-count,kind='stable')[:16]
                if method=='random':ids=np.random.default_rng(seed).choice(a**4,16,replace=False)
                if method=='fixed':ids=np.arange(16)
                if method=='full':ids=np.arange(a**4)
                return compile_maps(T,ids)
            data={'motif':programs(1024,32),'flat':programs(1024,32,True),
                  'new':words[ordering[16:32]][r.integers(16,size=(1024,32))].reshape(1024,-1)}
            data['renamed']=(data['motif']+1)%a
            data['changed']=data['motif']
            for method in ['direct','fixed','random','frequent','full']:
                lib,setup=median(lambda:fit(method))
                size=sum(q.nbytes for q in lib) if lib is not None else 0
                for workload,x in data.items():
                    M=T if workload!='changed' else np.roll(T,1,axis=0)
                    inv=lambda u:(u-1)%a if workload=='renamed' else u
                    y=run(M,inv(x))[0]
                    stale=float((run(M,inv(x),lib)[0]==y).mean())
                    current=lib;refresh=0
                    if workload=='changed' and lib is not None:
                        ids=np.flatnonzero(lib[0]>=0)
                        current,refresh=median(lambda:compile_maps(M,ids))
                    (pred,hit),dur=median(lambda:run(M,inv(x),current))
                    assert np.array_equal(pred,y)
                    rows.append(dict(seed=seed,task=name,method=method,workload=workload,cases=len(x),inputs=x.size,
                         bytes=size,setup_ms=setup,refresh_ms=refresh,run_ms=dur,cold_ms=dur+setup+refresh,
                         us_per_correct=1000*(dur+setup+refresh)/len(y),lookups=128-96*hit,hit=hit,unrefreshed_acc=stale))
                if name=='permutation':
                    # Same algorithm in a scalar dispatch regime with string keys and no vector batching.
                    raw=[bytes(row.astype('uint8')) for row in data['motif'][:64]]
                    if lib is not None:
                        table={bytes(words[j].astype('uint8')):lib[1][slot].tolist() for j,slot in enumerate(lib[0]) if slot>=0}
                    else:table=None
                    p=T.tolist()
                    def scalar():
                        out=[]
                        for row in raw:
                            z=0
                            if table is None:
                                for v in row:z=p[v][z]
                            else:
                                for i in range(0,len(row),4):
                                    word=row[i:i+4];m=table.get(word)
                                    if m is not None:z=m[z]
                                    else:
                                        for v in word:z=p[v][z]
                            out.append(z)
                        return out
                    ans,ms=median(scalar,15)
                    assert np.array_equal(ans,run(T,data['motif'][:64])[0])
                    seq.append(dict(seed=seed,method=method,us_per_correct=1000*ms/64))
    for name,v in [('cost',rows),('scalar',seq)]:pd.DataFrame(v).to_csv(root/(name+'.csv'),index=False)
    (root/'meta.json').write_text(json.dumps(dict(seconds=time.perf_counter()-start,revision=git())))
if __name__=='__main__':main(Path(sys.argv[1]))
