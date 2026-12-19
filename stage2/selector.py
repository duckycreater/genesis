"""Probe ambiguities of Table 97. All alternatives are post-hoc sensitivity checks."""
import csv,time,sys,json,itertools
from pathlib import Path
import numpy as np
from probes import intervals

def run(root):
    start=time.perf_counter()
    raw=list(csv.DictReader(open('results/stream/A.csv')))
    y=np.array([[float(row[k]) for k in ['hit','brier','work','error']] for row in raw]).reshape(6000,2,4)
    x=[]
    for row in raw[::2]:
        s=row['sequence']
        p=np.array([float(row['p'+str(j)]) for j in range(4)])
        a,b=sorted(p)[-2:]
        x.append([1,intervals(s,6)[1],len(s),len(set(s)),b,b-a,p@p,
                  sum(i==j for i,j in zip(s,s[1:]))/(len(s)-1),sum(s.count(i)**2 for i in set(s))])
    x=np.array(x)
    sd=x[:3000].std(0);sd[sd==0]=1
    x[:,1:]=(x[:,1:]-x[:3000,1:].mean(0))/sd[1:]
    w=np.linalg.solve(x[:3000].T@x[:3000]+np.eye(9),x[:3000].T@y[:3000,0,3])
    cheap,exact=y[3000:].transpose(1,0,2)
    gain=exact-cheap
    gain[:,2]=exact[:,2]
    scores={'ridge':x[3000:]@w,'width':-x[3000:,1],'oracle':cheap[:,3]}
    scale=np.array([100,1,1,1])/3000
    reported={}
    for r in csv.DictReader(open('results/audit.csv')):
        if r['section']=='97':reported.setdefault(r['method'],[]).append(float(r['reported']))
    bounds={}
    with (root/'orders.csv').open('x',newline='') as f:
        out=csv.writer(f);out.writerow(['method','order','top1','brier','work','error','matching_cells'])
        def record(name,kind,idx):
            z=(cheap.sum(0)+gain[idx].sum(0))*scale
            match=(np.round(z,5)==reported[name]).sum()
            out.writerow([name,kind,*z,match])
            if match==4:print('full match',name,kind)
        for name,s in scores.items():
            cut=np.sort(s)[-750]
            fixed=s>cut
            slots=750-int(fixed.sum())
            ties=np.sort(gain[s==cut],axis=0)
            base=cheap.sum(0)+gain[fixed].sum(0)
            lo=(base+ties[:slots].sum(0))*scale
            hi=(base+ties[-slots:].sum(0))*scale
            bounds[name]=dict(tied=len(ties),slots=slots,min=lo.tolist(),max=hi.tolist(),
                              inside=bool(((lo-5.01e-6<=reported[name])&(reported[name]<=hi+5.01e-6)).all()))
            if len(ties)<=30:
                possible=0
                subsets=itertools.combinations(range(len(ties)),slots)
                while batch:=list(itertools.islice(subsets,5000)):
                    values=(base+gain[s==cut][np.array(batch)].sum(1))*scale
                    possible+=int((np.round(values,5)==reported[name]).all(1).sum())
                bounds[name]['joint_matches']=possible
            for method in ('stable','quicksort','heapsort'):
                record(name,method+' negated',np.argsort(-s,kind=method)[:750])
                record(name,method+' tail',np.argsort(s,kind=method)[-750:])
            record(name,'partition',np.argpartition(-s,749)[:750])
        for seed in [0,1,7,42,99,123,2025,2026]:
            record('random',f'choice {seed}',np.random.default_rng(seed).choice(3000,750,replace=False))
            record('random',f'permute {seed}',np.random.default_rng(seed).permutation(3000)[:750])
            record('random',f'scores {seed}',np.argsort(-np.random.default_rng(seed).random(3000))[:750])
    bounds.update(seconds=time.perf_counter()-start,numpy=np.__version__)
    (root/'selector.json').write_text(json.dumps(bounds,indent=2))
    print(bounds)

if __name__=='__main__':run(Path(sys.argv[1]))
