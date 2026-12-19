"""Post-audit diagnostic: can final labels alone recover a closed transition table?
Paired unrestricted linear matrix vs stochastic matrix, identical starting actions.
The output basis and state count are given. No transitions are supplied in training.
"""
from pathlib import Path
import sys,csv,json,time,itertools,hashlib,subprocess
import torch
import numpy as np
from train import table
from .tasks import families
from torch.nn import functional as F

def exact(k):
    if k==0:return table.T.astype('int64')
    if k==1:return np.array([[(i+j)%5 for i in range(5)] for j in range(5)])
    if k==2:return np.array([[j if j<4 else (i+2*j-7)%4 for i in range(4)] for j in range(6)])
    if k==3:return np.array([[(i+(i==j))%4 if j<4 else (i+j-3)%4 for i in range(4)] for j in range(6)])
    return np.array([[1,1,2,3],[0,2,2,3],[0,1,3,3],[0,1,2,0],[3,2,1,0]])

def cases(T,seed):
    rng=np.random.default_rng(seed)
    rows=[]
    for n in range(1,5):
        group=[p for p in itertools.product(range(len(T)),repeat=n) if (1,2) not in zip(p,p[1:])]
        rng.shuffle(group)
        rows.append(group)
    ordered=[p for row in itertools.zip_longest(*rows) for p in row if p is not None][:256]
    assert len(ordered)==256
    x=np.full((len(ordered),4),len(T),dtype='int64')
    y=[]
    for i,p in enumerate(ordered):
        x[i,:len(p)]=p
        a=0
        for j in p:a=T[j,a]
        y.append(a)
    return torch.from_numpy(x),torch.LongTensor(y)

def targets(T,x):
    y=np.zeros(len(x),dtype='int64')
    for op in x.T:y=T[op,y]
    return y

def compose(A,x):
    # A[operator,source,destination]. Identity is padding, with no trainable row.
    m=A.shape[-1]
    mats=torch.cat((A,torch.eye(m,dtype=A.dtype)[None]))
    state=mats[x[:,0],0]
    for a in x[:,1:].T:state=(state[:,None]@mats[a]).squeeze(1)
    return state

def fit(T,seed,n,constrained):
    x,y=cases(T,seed)
    torch.manual_seed(seed)
    w=.25*torch.randn(*T.shape,T.shape[1],dtype=torch.float64)
    if not constrained:w=w.softmax(-1)
    w.requires_grad_()
    opt=torch.optim.Adam([w],lr=.08)
    for _ in range(160):
        opt.zero_grad()
        a=w.softmax(-1) if constrained else w
        loss=F.cross_entropy(6*compose(a,x[:n]),y[:n])
        loss.backward()
        torch.nn.utils.clip_grad_norm_([w],1.,error_if_nonfinite=True)
        opt.step()
    return (w.softmax(-1) if constrained else w).detach()

def main(root,pilot):
    start=time.perf_counter()
    torch.set_num_threads(1)
    data_hash=hashlib.sha256()
    saved={}
    with (root/'curves.csv').open('x',newline='') as f:
        w=csv.writer(f)
        w.writerow('task seed n method params exposures products_flop train_time cell_accuracy certified soft8 hard8 hard128 hard1024'.split())
        for k in ([0,2] if pilot else range(5)):
            T=exact(k)
            m=T.shape[1]
            rng=np.random.default_rng(200710+k)
            seq=rng.integers(len(T),size=(512,1024))
            j=rng.integers(7,size=len(seq))
            seq[np.arange(len(seq)),j]=1
            seq[np.arange(len(seq)),j+1]=2
            gold=[targets(T,seq[:,:l]) for l in [8,128,1024]]
            data_hash.update(seq.tobytes())
            for seed in ([101] if pilot else [103,211,307]):
                x,y=cases(T,seed)
                data_hash.update(x.numpy().tobytes()+y.numpy().tobytes())
                for n in ([32] if pilot else [16,32,64,128,256]):
                    for method in ['linear','stochastic']:
                        t=time.perf_counter()
                        a=fit(T,seed,n,method=='stochastic')
                        dt=time.perf_counter()-t
                        saved[f'{k}_{seed}_{n}_{method}']=a.numpy()
                        learned=a.argmax(-1).numpy()
                        soft=compose(a,torch.LongTensor(seq[:,:8])).argmax(1).numpy()
                        hard=[np.mean(targets(learned,seq[:,:l])==y) for l,y in zip([8,128,1024],gold)]
                        if np.array_equal(learned,T):assert min(hard)==1
                        w.writerow([families[k],seed,n,method,a.numel(),160*n,6*3*n*m*m*160,dt,np.mean(learned==T),np.array_equal(learned,T),np.mean(soft==gold[0]),*hard])
            print(families[k],time.perf_counter()-start,flush=True)
    np.savez(root/'weights.npz',**saved)
    (root/'meta.json').write_text(json.dumps(dict(seconds=time.perf_counter()-start,sha=data_hash.hexdigest(),revision=subprocess.check_output(['git','rev-parse','HEAD']).decode().strip(),cloud_usd=0)))

if __name__=='__main__':
    root=Path(sys.argv[1]);root.mkdir(parents=True)
    main(root,'pilot' in sys.argv)
