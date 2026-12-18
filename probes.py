"""Independent reconstructions of sections 67-69 and 90-100. All data here is exploratory."""
import csv, itertools, json, time, subprocess, hashlib, sys, os
from pathlib import Path
os.environ['OPENBLAS_NUM_THREADS']='1'
import numpy as np

P=list(itertools.permutations(range(4)))
A="ABCDEF AABBCC ABABCC ABCABC ABCCBA AAAAAA AABBCCDDEEFF ABCDEFABCDEF ABCDEFFEDCBA ABACBC ABACADAEAF ABCBAD".split()

def d2(n,i,mode):
    rng=np.random.default_rng(1000*n+i)
    k=rng.normal(size=(n,32))
    if mode=='near': k[1::2]=k[::2]+.25*k[1::2]
    k/=np.linalg.norm(k,axis=1,keepdims=True)
    y=rng.integers(64,size=n)
    target=y.copy()
    idx=np.arange(n)
    if mode=='rewrite':
        target[::2]=(target[::2]+1)%64
        idx=np.r_[idx,idx[::2]]
        y=np.r_[y,target[::2]]
    add=np.zeros((64,32))
    delta=add.copy()
    for key,val in zip(k[idx],np.eye(64)[y]):
        add+=np.outer(val,key)
        delta+=np.outer(val-delta@key,key)
    def fifo(cap):
        return y[::-1][:cap][(k@k[idx[::-1][:cap]].T).argmax(1)]
    return [100*np.mean(a==target) for a in ((k@add.T).argmax(1),(k@delta.T).argmax(1),fifo(128),fifo(60))]

def generate(seed,pattern=None):
    r=np.random.default_rng(seed)
    s=tuple(map(int,r.permutation(list(range(6))*2))) if pattern is None else tuple(ord(a)-65 for a in pattern)
    f=[]; C=[]
    for _ in range(max(s)+1):
        p=P[r.integers(24)]
        f.append(p)
        i,j=r.choice(4,2,replace=False)
        C.append([g for g in P if (g[i],g[j])==(p[i],p[j])])
        assert len(C[-1])==2
    y=x=int(r.integers(4))
    for a in s:y=f[a][y]
    return (s,C,x),y

def brute(s,C,x):
    hist=np.zeros(4)
    for fs in itertools.product(*C):
        z=x
        for j in s:z=fs[j][z]
        hist[z]+=1
    return hist/hist.sum()

def intervals(s,cap):
    busy=[0]*len(s)
    keep=set()
    for a in sorted(set(s),key=lambda a:(-(s.count(a)-1)/max(1,len(s)-1-s[::-1].index(a)-s.index(a)),s.index(a))):
        span=range(s.index(a),len(s)-1-s[::-1].index(a))
        if span and all(busy[t]<cap for t in span):
            keep.add(a)
            for t in span:busy[t]+=1
    return keep,max(busy)

def solve(s,C,x,b):
    # Sparse variable elimination. The bit mask is canonical outside live intervals.
    keep=set(s) if b=='exact' else intervals(s,b)[0] if b else set()
    rows={(x,0):1}
    peak=1; work=0
    for t,a in enumerate(s):
        nxt={}
        bit=1<<a
        reuse=a in keep and a in s[:t]
        live=a in keep and a in s[t+1:]
        for (z,bits),mass in rows.items():
            for u in ((int(bool(bits&bit)),) if reuse else (0,1)):
                key=(C[a][u][z],bits|bit if u and live else bits&~bit)
                nxt[key]=nxt.get(key,0)+mass
                work+=1
        peak=max(peak,len(nxt))
        rows=nxt
    return np.array([rows.get((i,0),0) for i in range(4)])/sum(rows.values()),work,peak

def mc(s,C,x,k,rng):
    counts=[0]*4
    for row in rng.integers(2,size=(k,len(C))).tolist():
        z=x
        for a in s:z=C[a][row[a]][z]
        counts[z]+=1
    return np.array(counts)/k,k*len(s),None

def metrics(q,y,p):
    return [float(q.argmax()==y),float(((q-np.eye(4)[y])**2).sum()),float(((q-p)**2).sum())]

def gate(X,Y):
    X=np.array(X,float)
    sd=X[:3000].std(0); sd[sd==0]=1
    X[:,1:]=(X[:,1:]-X[:3000,1:].mean(0))/sd[1:]
    train=X[:3000]; val=X[3000:]
    Y=np.array(Y)
    w=np.linalg.solve(train.T@train+np.eye(9),train.T@Y[:3000,0,2])
    scores=dict(ridge=val@w,width=-val[:,1],random=np.random.default_rng(123).random(3000),oracle=Y[3000:,0,2])
    cheap,exact=Y[3000:].transpose(1,0,2)
    out=dict(cheap=cheap.mean(0).tolist(),exact=exact.mean(0).tolist(),weights=w.tolist())
    for name,score in scores.items():
        take=np.argsort(-score)[:750]
        z=cheap.copy()
        z[take]=exact[take]
        z[take,3]+=cheap[take,3]
        out[name]=z.mean(0).tolist()
    return out

def run(root):
    start=time.perf_counter()
    summary={}
    with (root/'d2.csv').open('w',newline='') as f:
        w=csv.writer(f); w.writerow('mode n seed add delta fifo128 fifo60'.split())
        for mode,n in itertools.product(['random','near','rewrite'],[8,16,32,64,128,256]):
            z=np.array([d2(n,i,mode) for i in range(100)])
            for i,row in enumerate(z):w.writerow([mode,n,1000*n+i,*row])
            summary[mode+str(n)]=[*z.mean(0),z[:,1].std(ddof=1)]
    summary['d2_s']=time.perf_counter()-start
    X=[]; Y=[]
    methods=[0,1,2,3,'exact','m6','m8','m11','m16']
    for phase in ['A','B']:
        with (root/(phase+'.csv')).open('w',newline='') as f:
            w=csv.writer(f); w.writerow('seed sequence x y method hit brier error work peak us p0 p1 p2 p3'.split())
            for h,pat in enumerate(A if phase=='A' else [None],1):
                rows=[]
                for seed in (range(h*10000,h*10000+500) if pat else range(200000,203000)):
                    args,y=generate(seed,pat)
                    s,C,x=args
                    p=brute(*args)
                    rec=[]
                    for m in ([0,'exact'] if pat else methods):
                        if m=='m6': stream=np.random.default_rng(seed+300000)
                        rng=stream if str(m).startswith('m') else None
                        t=time.perf_counter_ns()
                        q,work,peak=mc(*args,int(m[1:]),rng) if rng else solve(*args,m)
                        us=(time.perf_counter_ns()-t)/1000
                        assert abs(q.sum()-1)<1e-14 and (m!='exact' or np.array_equal(p,q))
                        if m==0:
                            if pat=='ABCDEF':assert np.array_equal(p,q)
                            a,b=sorted(q)[-2:]
                            X.append([1,intervals(s,6)[1],len(s),len(C),b,b-a,q@q,sum(i==j for i,j in zip(s,s[1:]))/(len(s)-1),sum(s.count(i)**2 for i in set(s))])
                        vals=metrics(q,y,p)+[work,peak,us]
                        rec.append(vals)
                        w.writerow([seed,''.join(map(str,s)),x,y,m,*vals,*q])
                    rows.append(rec)
                    if pat:Y.append(np.array(rec)[:,:4])
                z=np.array(rows,float)
                if pat:summary[pat]=z[:,:,:4].mean(0).tolist()
                else:
                    indices=np.random.default_rng(123).integers(3000,size=(2000,3000))
                    for m,results in zip(methods,z.transpose(1,0,2)):
                        diff=results[:,0]-z[:,0,0]
                        summary[str(m)]=dict(mean=results[:,:4].mean(0).tolist(),median_us=np.median(results[:,5]),peak=None if np.isnan(results[0,4]) else int(results[:,4].max()),wins=int((diff>0).sum()),losses=int((diff<0).sum()),worse=int((results[:,2]>z[:,0,2]).sum()),ci=np.percentile(100*diff[indices].mean(1),[2.5,97.5]).tolist())
        if phase=='A':summary['selector']=gate(X,Y)
    summary.update(elapsed=time.perf_counter()-start,revision=subprocess.check_output(['git','rev-parse','HEAD']).decode().strip(),python=sys.version,numpy=np.__version__,hashes={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in root.glob('*.csv')})
    (root/'summary.json').write_text(json.dumps(summary,indent=2))

if __name__=='__main__':
    root=Path(sys.argv[1]); root.mkdir(parents=True)
    run(root)


