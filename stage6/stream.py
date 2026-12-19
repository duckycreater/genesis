"""E65 economic tests and E66 context/retention controls."""
from .acquire import *
from .world import SEEDS
from stage5.reuse import inputs,direct,Library
from collections import OrderedDict,deque
import pandas as pd,pickle

def catalyst(seed):
    rng=np.random.default_rng([seed,650])
    for name in ('frequent','rare','independent','changing','unfamiliar','drift','unannounced'):
        data=inputs(rng,name)
        # A visible output convention changes every eight calls. Equally available to all.
        masks=np.repeat(rng.integers(0,256,16),8)
        gold=[direct(*v)^int(k) for v,k in zip(data,masks)]
        for rep in range(5):
            for mode in rng.permutation(['direct','whole','prefix','modulate']):
                out=[];cost=[];t=clock()
                cache=None if mode=='direct' else Library('whole' if mode=='whole' else 'adaptive')
                for i,((ops,s,x),key) in enumerate(zip(data,masks)):
                    if name=='unannounced' and mode=='modulate':cache.last=ops
                    if mode=='direct':y=direct(ops,s,x)^int(key)
                    elif mode=='modulate':y=cache.call(ops,s,x,i)^int(key)
                    else:
                        # Context compiled into a final primitive; an announced mask change invalidates this trace.
                        if i==0 or key!=masks[i-1] or (ops is not prior and name!='unannounced'):
                            version=ops+(np.arange(256,dtype=np.int32)^int(key),)
                        if name=='unannounced' and i>0 and ops is not prior:
                            version=ops+(np.arange(256,dtype=np.int32)^int(key),)
                            if key==masks[i-1]:cache.last=version
                        prior=ops
                        y=cache.call(version,s+(len(ops),),x,i)
                    out.append(y);cost.append(clock()-t)
                for i,(p,g,ns) in enumerate(zip(out,gold,cost)):
                    yield dict(seed=seed,task=name,rep=rep,method=mode,batch=i+1,ns=ns,correct=np.array_equal(p,g),
                        peak=cache.peak if cache else 0,builds=cache.fits if cache else 0)

def feats(x):
    return np.column_stack((x,-x))
class Online:
    def __init__(self,mode):
        self.mode=mode;self.table=OrderedDict();self.replay=deque(maxlen=64)
    def predict(self,x,k):
        if self.mode=='replay':
            p=[(a,b) for a,b,c in self.replay if c==k]
            if p:
                a,b=zip(*p);return feats(x)[:,np.argmax(feats(np.stack(a)).T@np.array(b))]
            return np.zeros(len(x))
        key=k if self.mode.startswith('v') else 0
        if key not in self.table:return np.zeros(len(x))
        return feats(x)[:,self.table[key].argmax()]
    def observe(self,x,y,k):
        if self.mode=='replay':
            self.replay.append((x.copy(),int(y),k));return
        if self.mode=='frozen' and getattr(self,'locked',False):return
        key=k if self.mode.startswith('v') else 0
        if key not in self.table:
            if self.mode=='v2' and len(self.table)>=2:self.table.popitem(last=False)
            self.table[key]=np.zeros(12)
        self.table.move_to_end(key)
        self.table[key]*=.85
        self.table[key]+=feats(x[None])[0]*y

def sequence(seed):
    rng=np.random.default_rng([seed,660])
    # No task or true change indicators are passed to the predictor. Only a possibly unreliable key.
    events=[('original',0,0),('inverted',1,6),('repeat',0,0),('unrelated',2,3),
            ('noise',0,0),('inversion_returns',1,6),('base_returns',0,0),('hidden',0,6),('recovery',0,0)]
    q=rng.choice([-1,1],(256,6));fq=feats(q)
    for ep in range(24):
        runs={m:Online(m) for m in ['current','frozen','replay','v2','v3']}
        for step,(task,k,h) in enumerate(events):
            x=rng.choice([-1,1],(32,6));y=feats(x)[:,h].copy()
            if task=='noise':y[8:16]*=-1
            for method,net in runs.items():
                labels=[];ns=0
                for j,(a,b) in enumerate(zip(x,y)):
                    t=clock()
                    p=net.predict(a[None],k)[0];net.observe(a,b,k)
                    ns+=clock()-t
                    labels.append(p==feats(a[None])[0,h])
                    if j in (0,3,7,15,31):
                        key=dict(seed=seed,episode=ep,step=step,task=task,context=k,method=method,n=j+1)
                        active=net.predict(q,k);old=net.predict(q,0)
                        yield dict(**key,ns=ns,prequential=np.mean(labels),active=np.mean(active==fq[:,h]),
                            retained=np.mean(old==fq[:,0]),unavailable=np.mean(old==0),bytes=len(pickle.dumps(net)))
                net.locked=True
def main(root):
    t=clock();root.mkdir(parents=True)
    for f,fn in [('catalyst',catalyst),('retention',sequence)]:
        pd.DataFrame([v for seed in SEEDS for v in fn(seed)]).to_csv(root/(f+'.csv'),index=False)
    (root/'meta.json').write_text(json.dumps(dict(seconds=(clock()-t)*1e-9,revision=rev())))
if __name__=='__main__':
    with threadpool_limits(1):main(Path(sys.argv[1]))
