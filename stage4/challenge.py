"""Post-hoc audit. Recompute claims from raw JSON and use independent scalar memory baselines."""
from pathlib import Path
import time,sys,json,csv
import numpy as np,pandas as pd
from train import git,digest
from .transfer import structural,load,torch
from stage3.structural import build

def latest(x,mirror=False,capacity=None):
    pred=[]
    for row in x:
        pairs=list(zip(row[1:-1:2],row[2:-1:2]))
        if capacity:pairs=pairs[-capacity:]
        d=dict((v,k) if mirror else (k,v) for k,v in pairs)
        pred.append(d.get(row[-1],-100)+90)
    return np.array(pred)
def delta(x,keys,d,overwrite):
    W=np.zeros((len(x),4,d))
    eye=np.eye(4)
    for k,v in zip(x[:,1:-1:2].T,x[:,2:-1:2].T):
        u=keys[k]
        y=eye[v-20]
        if overwrite:y=y-(W@u[...,None]).squeeze(-1)
        W+=y[...,None]*u[:,None,:]
    return (W@keys[x[:,-1],:,None]).squeeze(-1).argmax(1)+110

@torch.no_grad()
def main(root):
    start=time.perf_counter();root.mkdir(parents=True)
    torch.set_num_threads(2);base=root.parent
    raw=[];cost=[];intervene=[];integrity=[]
    index=pd.read_csv(base/'report/runs.csv')
    for row in index.itertuples():
        p=Path(row.path)
        assert digest(p)==row.sha and digest(p.with_suffix('.npz'))==row.weights_sha
        if p.with_suffix('.pt').exists():assert digest(p.with_suffix('.pt'))==row.checkpoint
        if row.group!='mixed':continue
        record=json.loads(p.read_text())
        final=record['curves'][-1]['dev']
        shifts=[(k,v[1]) for k,v in final.items() if k.endswith('_shift')]
        assert len(shifts)==8
        for omit in ['none','recall_and_binding']:
            scores=[v for k,v in shifts if omit=='none' or k.split('_')[0] not in ['binding','recall']]
            raw.append(dict(kind=row.kind,seed=row.seed,omit=omit,points=100*np.mean(scores)))
        if row.kind!='Route':continue
        # Keep the trained residual and projections but initialize a fresh router, force uniform weights, or restore the original.
        model,r=load(p)
        from .relations import make
        torch.manual_seed(row.seed)
        init=make('Route',48,2,128)
        saved=[b.control.clone() for b in model.blocks]
        train=build(row.seed,r['config'])[0][0].reshape(-1,16)
        seen=set(map(bytes,train))
        for task,variant,x,y in structural():
            if task not in ['recall_shift','binding_iid'] or variant not in ['original','new_key','mirror']:continue
            integrity.append(dict(task=task,variant=variant,seed=row.seed,train_overlap=sum(bytes(v) in seen for v in x.numpy())))
            for method in ['original','reset','uniform']:
                for i,b in enumerate(model.blocks):
                    b.control.copy_({'original':saved[i],'reset':init.blocks[i].control,'uniform':torch.zeros_like(b.control)}[method])
                pred=model(x,last=True)[0][:,0].argmax(1)
                intervene.append(dict(seed=row.seed,task=task,variant=variant,method=method,acc=float((pred==y).double().mean())))
    for task,variant,tx,ty in structural():
        if task not in ('binding_iid','recall_shift') or variant not in ('original','new_key','mirror'):continue
        x=tx.numpy();y=ty.numpy()
        for seed in [503,509,521]:
            for d in [4,16,64]:
                rng=np.random.default_rng(seed)
                keys=rng.normal(size=(128,d))
                keys/=np.linalg.norm(keys,axis=1,keepdims=True)
                for method in (['delta','add'] if variant!='mirror' else [])+(['latest','layout_oracle'] if d==4 else []):
                    times=[]
                    for _ in range(7):
                        tick=time.perf_counter()
                        if method in ['delta','add']:pred=delta(x,keys,d,method=='delta')
                        else:pred=latest(x,method=='layout_oracle' and variant=='mirror')
                        times.append(time.perf_counter()-tick)
                    correct=(pred==y).sum()
                    if method=='layout_oracle':assert correct==len(x)
                    cost.append(dict(seed=seed,task=task,variant=variant,d=d,method=method,accuracy=correct/len(y),
                        us_per_correct=np.median(times)*1e6/correct if correct else None))
    for k,v in [('removal',raw),('controls',cost),('ablation',intervene),('overlap',integrity)]:
        pd.DataFrame(v).to_csv(root/(k+'.csv'),index=False)
    (root/'meta.json').write_text(json.dumps(dict(seconds=time.perf_counter()-start,revision=git())))
if __name__=='__main__':main(Path(sys.argv[1]))
