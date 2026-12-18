"""Exploratory S0 experiment. Each bit is a complete binary assignment.
Fresh dev seeds 400000:403000. Require agreement with brute on every case.
Compare median call cost with MC16 and exact elimination. No transfer claim.
"""
from probes import generate,brute,solve,mc,metrics,np,Path,sys,csv,time,json,hashlib,subprocess

def masks(n):
    size=1<<n
    full=(1<<size)-1
    return [(full//((1<<(1<<j))+1),full^(full//((1<<(1<<j))+1))) for j in range(n)]

# Structural constants only, no knowledge of permutation or example.
MASKS={n:masks(n) for n in range(1,13)}

def packed(s,C,x):
    mask=MASKS[len(C)]
    a=[0]*4
    a[x]=(1<<(1<<len(C)))-1
    for j in s:
        p,q=C[j]
        lo,hi=mask[j]
        # Bijective transitions. Each branch writes once per destination.
        b=[0]*4
        for i in range(4):b[p[i]]=a[i]&lo
        for i in range(4):b[q[i]]|=a[i]&hi
        a=b
    return np.array([z.bit_count() for z in a])/(1<<len(C))

def run(folder):
    folder.mkdir(parents=True)
    start=time.perf_counter()
    out=folder/'paired.csv'
    with out.open('w',newline='') as f:
        w=csv.writer(f); w.writerow('seed method hit brier error ns'.split())
        for i in range(-100,3000):
            seed=400000+i
            args,y=generate(seed)
            p=brute(*args)
            rng=np.random.default_rng(seed+300000)
            methods=[('packed',lambda:packed(*args)),('mc16',lambda:mc(*args,16,rng)[0]),
                     ('exact',lambda:solve(*args,'exact')[0]),('b2',lambda:solve(*args,2)[0])]
            for k in np.random.default_rng(seed+100000).permutation(len(methods)):
                name,fn=methods[k]
                t=time.perf_counter_ns()
                q=fn()
                ns=time.perf_counter_ns()-t
                if name in ('packed','exact'):assert np.array_equal(p,q)
                if i>=0:w.writerow([seed,name,*metrics(q,y,p),ns])
    raw=list(csv.DictReader(out.open()))
    results={}
    for name,_ in methods:
        a=np.array([[float(r[j]) for j in ['hit','brier','ns']] for r in raw if r['method']==name])
        results[name]=dict(top1=a[:,0].mean(),brier=a[:,1].mean(),us=np.percentile(a[:,2]/1000,[50,95]).tolist())
    results.update(seconds=time.perf_counter()-start,revision=subprocess.check_output(['git','rev-parse','HEAD']).decode().strip(),sha=hashlib.sha256(out.read_bytes()).hexdigest())
    (folder/'summary.json').write_text(json.dumps(results,indent=2))
    print(results)

if __name__=='__main__':run(Path(sys.argv[1]))
