"""Learn only from visible symbols. Simulators and equivalence queries are separated from fitting."""
from pathlib import Path
import time,sys,json,pickle
from collections import Counter
import numpy as np,pandas as pd
from train import git
from stage3.discovery import system,active

def traces(machine,n,r,missing,flip):
    T,y=machine
    inp=r.integers(2,size=(n,64));s=np.zeros(n,dtype=int)
    obs=[];states=[]
    for a in inp.T:
        s=T[s,a];obs.append(y[s]);states.append(s)
    truth=np.stack(obs,1)
    seen=truth^(r.random(truth.shape)<flip)
    seen[r.random(truth.shape)<missing]=-1
    return inp,seen,truth,np.stack(states,1)

def histories(x,seen):
    for row,y in zip(x.tolist(),seen.tolist()):
        h=()
        for a,b in zip(row,y):
            yield h,a,b
            h=(*h[-5:],(a,b))

def fit(x,seen):
    models=[]
    for k in range(7):
        freq={};logp=0
        for h,a,y in histories(x,seen):
            if y<0:continue
            key=(h[len(h)-k:] if len(h)>=k else h,a)
            pair=freq.setdefault(key,[0,0])
            logp+=np.log((pair[y]+.5)/(sum(pair)+1))
            pair[y]+=1
        models.append((freq,logp))
    return models

def predict(models,x,seen):
    w=np.array([z for _,z in models])
    w=np.exp(w-w.max());w/=w.sum()
    cases=list(histories(x,seen))
    probs=[]
    for k,(freq,_) in enumerate(models):
        pairs=np.array([freq.get((h[max(0,len(h)-k):],a),(0,0)) for h,a,_ in cases])
        probs.append((pairs[:,1]+.5)/(1+pairs.sum(1)))
    p=np.stack(probs,1)
    return p,w,(p*w).sum(1)

def main(root):
    start=time.perf_counter();root.mkdir(parents=True)
    data=[];cost=[]
    for seed in [503,509,521]:
        for family,n in [('cycle',6),('cycle',32),('erase',16),('delayed',16),('alias',32)]:
            machine=system(family,n,seed);rng=np.random.default_rng(1000+seed)
            # Active control receives exact membership and equivalence queries.
            t=time.perf_counter()
            oracle,mq,eq=active(machine)
            oracle_s=time.perf_counter()-t
            for missing,flip in [(.35,0.),(.35,.1)]:
                x,o,_,s=traces(machine,128,rng,missing,flip)
                X,Y,truth,z=traces(machine,32,rng,missing,flip)
                gold=truth.ravel().astype(bool)
                for m in (8,32,128):
                    key=dict(family=family,n=n,seed=seed,flip=flip,missing=missing,inputs=m*64)
                    tick=time.perf_counter()
                    models=fit(x[:m],o[:m])
                    ft=time.perf_counter()-tick
                    tick=time.perf_counter()
                    p,w,avg=predict(models,X,Y)
                    pt=time.perf_counter()-tick
                    # A detector flags confident disagreements with depth zero before seeing the target.
                    base=p[:,0]
                    flag=((avg>=.5)!=(base>=.5))&(np.maximum(avg,1-avg)>=.90)
                    changed=np.where(flag,avg,base)
                    fixed=(base>=.5)!=gold
                    cost.append(dict(**key,fit_s=ft,predict_s=pt,visible=int((o[:m]>=0).sum()),
                          bytes=len(pickle.dumps(models,protocol=5)),contexts=sum(len(d) for d,_ in models),
                          posterior=json.dumps(w.tolist()),oracle_classes=len(oracle[1]),mq=mq,eq=eq,oracle_s=oracle_s,
                          unseen_states=len(set(z.ravel())-set(s[:m].ravel())),flags=flag.sum(),
                          corrected=(flag&fixed).sum(),damaged=(flag&~fixed).sum(),missed=(~flag&fixed).sum()))
                    for method,prob in [('zero',base),('fixed3',p[:,3]),('fixed6',p[:,6]),('bayes',avg),
                                        ('equal',p.mean(1)),('selective',changed)]:
                        confident=np.maximum(prob,1-prob)>=.90
                        wrong=(prob>=.5)!=gold
                        data.append(dict(**key,method=method,acc=1-wrong.mean(),brier=((prob-gold)**2).mean(),
                               loss=-np.log(np.where(gold,prob,1-prob)).mean(),
                               confident=confident.sum(),confident_wrong=(wrong&confident).sum()))
        print(seed,round(time.perf_counter()-start,2),flush=True)
    for name,v in [('scores',data),('cost',cost)]:pd.DataFrame(v).to_csv(root/(name+'.csv'),index=False)
    (root/'meta.json').write_text(json.dumps(dict(seconds=time.perf_counter()-start,revision=git())))
if __name__=='__main__':main(Path(sys.argv[1]))
