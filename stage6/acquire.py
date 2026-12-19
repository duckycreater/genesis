"""Source-only fit. No target loader, transform ID or evaluation data."""
import sys,hashlib,json,subprocess
from pathlib import Path
from time import perf_counter_ns as clock
from threadpoolctl import threadpool_limits
import numpy as np
from .world import source,SEEDS,FAMILIES,phi

def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def rev():return subprocess.check_output(['git','rev-parse','HEAD']).decode().strip()
def least(n,d):
    a,b=max(n,d),min(n,d)
    return int(2*a*b*b+4*b**3+2*a*b)
def fit(tasks):
    w=np.column_stack([np.linalg.lstsq(phi(x),y,rcond=1e-10)[0] for x,y in tasks])
    u,s,_=np.linalg.svd(w,full_matrices=False)
    return w,u[:,s>s[0]*1e-8],s
def main(root):
    start=clock();root.mkdir(parents=True);records=[]
    for seed in SEEDS:
        for fam in FAMILIES:
            tasks=list(source(seed,fam))
            t=clock();w,u,s=fit(tasks);ns=clock()-t
            file=root/f'{fam}-{seed}.npz'
            np.savez(file,W=w,U=u,S=s)
            records.append(dict(seed=seed,family=fam,sha=digest(file),rank=u.shape[1],ns=ns,
                bytes=u.nbytes,bank_bytes=w.nbytes,examples=960,
                ops=10*(least(96,28)+96*21)+least(28,10)))
    (root/'meta.json').write_text(json.dumps(dict(records=records,seconds=(clock()-start)*1e-9,revision=rev()),indent=2))
if __name__=='__main__':
    with threadpool_limits(1):main(Path(sys.argv[1]))
