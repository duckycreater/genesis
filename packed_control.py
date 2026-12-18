"""Same bit operations for exact and MC16. Fresh dev seeds. Measure scaling."""
import random,hashlib,time,json,sys,csv,subprocess
from bit_probe import MASKS
from probes import np,Path,generate,brute,metrics

def infer(s,C,x,rng=None):
    n=len(C)
    k=16 if rng else 1<<n
    allbits=(1<<k)-1
    if rng:
        masks=[]
        for _ in range(n):
            hi=rng.getrandbits(k)
            masks.append((allbits^hi,hi))
    else:masks=MASKS[n]
    state=[0]*4
    state[x]=allbits
    for j in s:
        p,q=C[j]
        lo,hi=masks[j]
        nxt=[0]*4
        for i in range(4):nxt[p[i]]=state[i]&lo
        for i in range(4):nxt[q[i]]|=state[i]&hi
        state=nxt
    return np.array([z.bit_count() for z in state])/k

def run(folder):
    begin=time.perf_counter()
    folder.mkdir(parents=True)
    path=folder/'results.csv'
    summary={}
    with path.open('w',newline='') as f:
        w=csv.writer(f)
        w.writerow('n seed method hit brier error ns'.split())
        for n in [6,8,10,12]:
            raw=[]
            for seed in range(500000+n*1000-50,500000+n*1000+500):
                gen=random.Random(seed)
                names=list(range(n))*2
                gen.shuffle(names)
                (s,C,x),y=generate(seed,''.join(chr(65+j) for j in names))
                p=brute(s,C,x)
                rng=random.Random(seed+300000)
                row={}
                for method in gen.sample(['exact','mc16'],2):
                    stream=rng if method=='mc16' else None
                    t=time.perf_counter_ns()
                    q=infer(s,C,x,stream)
                    dt=time.perf_counter_ns()-t
                    if stream is None:assert np.array_equal(p,q)
                    row[method]=[*metrics(q,y,p),dt]
                if seed>=500000+n*1000:
                    for method,v in row.items():w.writerow([n,seed,method,*v])
                    raw.append([row['exact'],row['mc16']])
            a=np.array(raw)
            summary[n]=dict(top1=a[:,:,0].mean(0).tolist(),brier=a[:,:,1].mean(0).tolist(),median_us=np.median(a[:,:,3]/1000,axis=0).tolist())
    summary.update(seconds=time.perf_counter()-begin,revision=subprocess.check_output(['git','rev-parse','HEAD']).decode().strip(),sha=hashlib.sha256(path.read_bytes()).hexdigest())
    (folder/'summary.json').write_text(json.dumps(summary,indent=2))
    print(summary)

if __name__=='__main__':run(Path(sys.argv[1]))
