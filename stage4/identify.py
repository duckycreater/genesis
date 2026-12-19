"""Version-space control. Learn which positional operation and which value alphabet fit support."""
from .study import np,git,time,sys,Path,json
import pandas as pd
from itertools import permutations

def features(x):
    # x contains alternating keys and values or their mirror, plus the query.
    eq=x[:,:-1]==x[:,-1:]
    first=eq.argmax(1);last=eq.shape[1]-1-eq[:,::-1].argmax(1)
    # A missing neighbor is an invalid prediction, including adjacent to the final query.
    idx=np.stack([first-1,first+1,last-1,last+1],1)
    missing=(idx<0)|(idx>=eq.shape[1])|(~eq.any(1))[:,None]
    return np.where(missing,-1,np.take_along_axis(x,np.clip(idx,0,x.shape[1]-2),1))

def hypotheses(x,values):
    # No meaning for a key name. Only the four possible output symbols are given.
    idx=features(x)
    a=idx[:,:,None]==values
    z=np.where(a.any(-1),a.argmax(-1),4)
    maps=np.array([list(p)+[-1] for p in permutations(range(4))])
    return maps[:,z].transpose(1,0,2).reshape(len(x),-1)

def data(r,n,size,mirrored,alphabet,perm,first):
    key=r.integers(0,5,size=(n,size))+203
    ask=r.integers(5,size=n)+203
    j=r.random((n,size)).argsort(1)[:,:2]
    key[np.arange(n)[:,None],j]=ask[:,None]
    val=r.integers(4,size=(n,size))
    match=key==ask[:,None]
    source=match.argmax(1) if first else size-1-match[:,::-1].argmax(1)
    y=perm[val[np.arange(n),source]]
    x=np.stack([key,alphabet[val]],2)
    if mirrored:x=x[:,:,::-1]
    return np.column_stack([x.reshape(n,-1),ask]),y

def main(root):
    root.mkdir(parents=True)
    start=time.perf_counter();out=[]
    for seed in [503,509,521]:
        rng=np.random.default_rng(seed+190)
        for first in [False,True]:
            for mirror in [False,True]:
                for changed in [False,True]:
                    for trial in range(16):
                        alphabet=np.arange(4)+330
                        perm=rng.permutation(4) if changed else np.arange(4)
                        x,y=data(rng,16,7,mirror,alphabet,perm,first)
                        v,w=data(rng,128,28,mirror,alphabet,perm,first)
                        v[v<300]+=500
                        for m in [0,1,2,4,8,16]:
                            tick=time.perf_counter()
                            support=hypotheses(x[:m],alphabet) if m else np.empty((0,96),int)
                            ok=(support==y[:m,None]).all(0)
                            assert ok.any()
                            t=time.perf_counter()
                            z=hypotheses(v,alphabet)[:,ok]
                            # Invalid votes get equal mass on all available answers.
                            probs=((z[:,:,None]==np.arange(4))+.25*(z[:,:,None]<0)).mean(1)
                            dur=time.perf_counter()-t
                            assert np.allclose(probs.sum(1),1)
                            baseline=features(v)[:,3]-330
                            out.append(dict(seed=seed,trial=trial,first=first,mirror=mirror,changed=changed,n=m,
                              compatible=int(ok.sum()),fit_us=(t-tick)*1e6,batch_us=dur*1e6,
                              accuracy=(probs.argmax(1)==w).mean(),fixed=(baseline==w).mean(),
                              nll=-np.log(probs[np.arange(len(w)),w]).mean()))
    pd.DataFrame(out).to_csv(root/'rules.csv',index=False)
    (root/'meta.json').write_text(json.dumps(dict(seconds=time.perf_counter()-start,revision=git())))
if __name__=='__main__':main(Path(sys.argv[1]))
