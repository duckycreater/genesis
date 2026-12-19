"""E55/56. Prefix-only rule competition and contextual verification."""
from pathlib import Path
import sys,time,json,pickle
import numpy as np
import pandas as pd
from collections import deque

def features(x):
    a,b,c=x
    return np.array([a,b,c,1-a,1-b,1-c,a^b,a^c,b^c],float)

class Belief:
    def __init__(self,mode):
        self.mode=mode;self.t=0;self.errors=deque(maxlen=12)
        self.s=np.zeros(9 if mode in ['full','continuous'] else 3)
        self.history=deque(maxlen=16) if mode=='refine' else None
    def predict(self,x):
        f=features(x)[:len(self.s)]
        if self.mode=='continuous':
            return float(1/(1+np.exp(-np.clip(self.s@(2*f-1),-30,30))))
        p=.05+.9*f
        if self.mode=='single':return p[self.s.argmax()]
        w=np.exp(self.s-self.s.max())
        return float(w@p/w.sum())
    def update(self,x,y,p):
        self.t+=1
        if self.mode=='continuous':
            self.s=.98*self.s+.35*(y-p)*(features(x)*2-1)
            return
        self.s+=np.where(features(x)[:len(self.s)]==y,np.log(.95),np.log(.05))
        self.s-=self.s.max()
        if self.history is None:return
        self.history.append((tuple(x),int(y)))
        self.errors.append(abs(p-y)>.5)
        if sum(self.errors)>=4:
            self.s=np.zeros(9)
            for u,v in list(self.history)[-8:]:
                self.s+=np.where(features(u)==v,np.log(.95),np.log(.05))
            self.errors.clear()

def stream(rng,tag,n=96):
    x=rng.integers(0,2,(n,3))
    if tag=='equivalent':x[:48,1]=x[:48,0]
    truth=x[:,1].copy()
    if tag=='absent':truth=x[:,0]^x[:,1]
    if tag=='switch':truth[48:]=x[48:,0]
    if tag=='return':
        truth[32:64]=x[32:,0][:32]
    obs=truth.copy()
    if tag=='mislead':obs[:12]=x[:12,0]
    if tag=='noise':obs^=(rng.random(n)<.2)
    return x,obs,truth

def main(root):
    tick=time.perf_counter;start=tick();root.mkdir(parents=True)
    logs=[];cost=[];repair=[]
    for seed in (601,607,613):
        rng=np.random.default_rng(seed)
        for tag in ['stable','mislead','equivalent','absent','switch','return','noise']:
            for ep in range(16):
                x,y,g=stream(rng,tag)
                for method in ['single','fixed','full','continuous','refine']:
                    t=tick();model=Belief(method);pred=[]
                    for a,b in zip(x,y):
                        p=model.predict(a)
                        pred.append(p);model.update(a,b,p)
                    elapsed=tick()-t
                    key=dict(seed=seed,task=tag,episode=ep,method=method)
                    cost.append(dict(**key,us=elapsed*1e6,bytes=len(pickle.dumps(model))))
                    p=np.array(pred)
                    for j in range(0,len(y),8):
                        sl=slice(j,j+8);z=p[sl];label=g[sl]
                        logs.append(dict(**key,step=j+8,nll=-np.log(np.where(label,z,1-z)).mean(),
                            brier=np.mean((z-label)**2),acc=np.mean((z>=.5)==label),confidence=np.maximum(z,1-z).mean()))
        for task in ['invalid','valid_wrong','stale','binding','unseen_change','conflict','composed']:
            for ep in range(48):
                x=rng.integers(0,2,(96,3))
                truth=x[:,0]^x[:,1] if task=='composed' else x[:,1].copy()
                y=truth[:48].copy()
                if task=='conflict':y[::2]=1-y[::2]
                if task=='unseen_change':truth[48:]=x[48:,0]
                cache=truth[48:].copy()
                mask=rng.random(48)<.5
                wrong={'invalid':np.full(48,2),'stale':x[48:,0],'binding':np.roll(cache,1)}.get(task,1-cache)
                cache[mask]=wrong[mask]
                for method in ['range','single','refine','full']:
                    t=tick()
                    if method!='range':
                        m=Belief(method)
                        for a,b in zip(x[:48],y):m.update(a,b,m.predict(a))
                    fit=tick()-t;t=tick()
                    if method=='range':
                        flag=cache>1;out=cache.copy()
                    else:
                        p=np.array([m.predict(a) for a in x[48:]])
                        certain=np.maximum(p,1-p)>=.9
                        flag=(cache>1)|(certain&(cache!=(p>=.5)))
                        out=np.where(flag&certain,p>=.5,cache)
                    dt=tick()-t
                    bad=cache!=truth[48:];after=out!=truth[48:]
                    repair.append(dict(seed=seed,episode=ep,task=task,method=method,fit_us=fit*1e6,verify_us=dt*1e6,
                        bad=bad.sum(),clean=(~bad).sum(),detected=(flag&bad).sum(),false=(flag&~bad).sum(),
                        corrected=(bad&~after).sum(),damage=(~bad&after).sum(),remaining=after.sum()))
    for tag,rows in [('curve',logs),('cost',cost),('repair',repair)]:pd.DataFrame(rows).to_csv(root/(tag+'.csv'),index=False)
    (root/'meta.json').write_text(json.dumps(dict(seconds=tick()-start)))
if __name__=='__main__':main(Path(sys.argv[1]))
