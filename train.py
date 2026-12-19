import os
os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8'
import sys, json, time, subprocess, math, random, itertools, traceback, platform
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from models import Model
from data import sha,cache

protocol=json.loads(Path('protocol.json').read_text())
manifest=json.loads(Path('DATA_MANIFEST.json').read_text())
def git():return subprocess.check_output(['git','rev-parse','HEAD']).decode().strip()
def digest(p):return sha(p.read_bytes())

def targets(ids,valid,reset):
    y=torch.full_like(ids,-100)
    y[:,:-1]=torch.where(valid[:,:-1]&valid[:,1:]&~reset[:,1:],ids[:,1:],-100)
    return y

def optimizer(net,lr):
    return torch.optim.AdamW([dict(params=[p for p in net.parameters() if (p.ndim>=2)==matrix],
                                   weight_decay=.1 if matrix else 0.) for matrix in [True,False]],
                             lr=lr,betas=(.9,.95),eps=1e-8)

def update(net,opt,x,y,i,c,last=False):
    n=(y!=-100).sum().item()
    if not n:return None
    opt.zero_grad(set_to_none=True)
    z=net(x,last=last)[0]
    loss=F.cross_entropy(z.flatten(0,1),y.flatten(),reduction='sum')/n
    if not torch.isfinite(loss):raise ArithmeticError('nonfinite loss')
    loss.backward()
    norm=torch.nn.utils.clip_grad_norm_(net.parameters(),c.get('clip',1.),error_if_nonfinite=True)
    t=i/c['steps']
    factor=t/.05 if t<=.05 else .55+.45*math.cos(math.pi*(t-.05)/.95)
    for group in opt.param_groups:group['lr']=factor*c['lr']
    opt.step()
    return loss.item(),norm.item()

def checkpoint(path,net,opt,meta):
    tmp=path.with_suffix('.tmp')
    name,keys,pos,gauss,cacheval=np.random.get_state()
    torch.save(dict(model=net.state_dict(),opt=opt.state_dict(),meta=meta,py=random.getstate(),
                    np=(name,keys.tolist(),pos,gauss,cacheval),rng=torch.get_rng_state(),
                    gpu=torch.cuda.get_rng_state_all() if next(net.parameters()).is_cuda else []),tmp)
    token=digest(tmp)
    saved=torch.load(tmp,map_location='cpu',weights_only=True)
    for k,v in net.state_dict().items():
        assert torch.equal(v.cpu(),saved['model'][k]) and v.isfinite().all()
    assert digest(tmp)==token
    tmp.replace(path)
    return token

def restore(path,token,net,opt):
    if digest(path)!=token:raise ValueError('checksum mismatch')
    saved=torch.load(path,map_location='cpu',weights_only=True)
    net.load_state_dict(saved['model']); opt.load_state_dict(saved['opt'])
    random.setstate(saved['py']); np.random.set_state(saved['np'])
    torch.set_rng_state(saved['rng']); torch.cuda.set_rng_state_all(saved['gpu'])
    return saved['meta']

perms=list(itertools.permutations(range(3)))
table=np.array([[perms.index(tuple(p[i] for i in q)) for p in perms] for q in perms])
def labels(x):
    a=np.zeros(len(x),int)
    for op in x.T:a=table[a,op]
    return a

def state_data(c,seed):
    # A test family at length 64 is reserved by seed only. Never read during development.
    dev={}; banned=set()
    for n in c['dev_lengths']:
        rng=np.random.default_rng(8000+n)
        x=np.unique(rng.integers(6,size=(4096,n)),axis=0)
        rng.shuffle(x)
        y=labels(x)
        idx=np.concatenate([np.where(y==i)[0][:c['dev_cases']//6] for i in range(6)])
        assert len(idx)==c['dev_cases']
        dev[str(n)]=(x[idx]+1,y[idx,None]+8)
        banned.update(map(tuple,x[idx]))
    rng=np.random.default_rng(seed)
    x=rng.integers(6,size=(c['steps']*c['batch'],c['context']))
    for row in x:
        while tuple(row) in banned:row[:]=rng.integers(6,size=len(row))
    y=labels(x)[:,None]
    if c.get('prefix_targets'):
        y=np.stack([labels(x[:,:t]) for t in range(1,x.shape[1]+1)],1)
    return (x+1,y+8),dev

def lm_data(c,seed):
    assert sha((cache/'bpe.json').read_bytes())==manifest['tokenizer']
    rng=np.random.default_rng(seed)
    train=[];dev={}
    for r in manifest['records']:
        if r['split']=='test':continue
        domain=r['domain']
        ids=np.load(cache/(r['split']+domain+'.npy'))
        assert sha(ids.tobytes())==r['id_sha']
        top=len(ids)-c['context']
        if r['split']=='train':
            n=c['text'] if domain=='text' else c['batch']-c['text']
            start=rng.integers(top,size=(c['steps'],n))
            train.append(ids[start[...,None]+np.arange(c['context']+1)])
        else:
            start=np.linspace(0,top-1,c['dev_windows_per_domain'],dtype=int)
            block=ids[start[:,None]+np.arange(c['context']+1)]
            dev[domain]=(block[:,:-1],block[:,1:])
    t=np.concatenate(train,1).reshape(-1,c['context']+1)
    return (t[:,:-1],t[:,1:]),dev

def data(task,c,seed,device):
    pair,dev=(lm_data if task=='lm' else state_data)(c,seed)
    fingerprint=sha(b''.join(q.tobytes() for ab in [pair,*dev.values()] for q in ab))
    move=lambda ab:tuple(torch.tensor(v,device=device,dtype=torch.long) for v in ab)
    return move(pair),{k:move(v) for k,v in dev.items()},fingerprint

@torch.no_grad()
def evaluate(net,dev,last,batch):
    res={}
    for k,(x,y) in dev.items():
        total=correct=0
        for a,b in zip(x.split(batch),y.split(batch)):
            z=net(a,last=last)[0]
            total+=F.cross_entropy(z.flatten(0,1),b.flatten(),reduction='sum').item()
            correct+=(z.argmax(-1)==b).sum().item()
        res[k]=[total/y.numel(),correct/y.numel()]
    return res

def run(task,kind,seed,root,device='cuda'):
    clock=time.perf_counter
    start=clock()
    c=protocol[task]
    run_id=f'{task}-{kind}-{seed}'
    path=root/(run_id+'.json')
    if path.exists():raise FileExistsError(path)
    record=dict(id=run_id,config=c,kind=kind,seed=seed,task=task,revision=git(),
                manifest=digest(Path('DATA_MANIFEST.json')),protocol=digest(Path('protocol.json')),
                torch=str(torch.__version__),device=device,cloud_usd=0,curves=[],steps=[])
    last=task in ('state','terminal')
    sync=torch.cuda.synchronize
    try:
        random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
        torch.cuda.reset_peak_memory_stats()
        (X,Y),dev,record['data']=data(task,c,seed,device)
        net=Model(kind,c['d'],c['depth'],c['vocab']).to(device)
        record['params']=sum(p.numel() for p in net.parameters())
        opt=optimizer(net,c['lr'])
        batch=c['batch']
        record['setup_s']=clock()-start
        elapsed=0.
        for i in range(c['steps']+1):
            if i:
                offset=(i-1)*batch
                x,y=X[offset:offset+batch],Y[offset:offset+batch]
                sync();t=clock()
                loss,norm=update(net,opt,x,y,i,c,last)
                sync();duration=clock()-t
                elapsed+=duration
                record['steps'].append([i,loss,norm,duration])
            if i in c['checkpoints']:
                t=clock()
                scores=evaluate(net,dev,task!="lm",batch)
                if not np.isfinite(list(scores.values())).all():raise ArithmeticError('invalid dev')
                row=dict(step=i,inputs=i*batch*c['context'],targets=i*batch*Y.shape[1],train_s=elapsed,dev=scores,eval_s=clock()-t)
                record['curves'].append(row)
                if i:
                    t=clock()
                    meta={k:v for k,v in record.items() if k not in ['steps','curves','checkpoint']}
                    meta.update(step=i,targets=row['targets'],offset=i*batch)
                    record['checkpoint']=checkpoint(path.with_suffix('.pt'),net,opt,meta)
                    row['save_s']=clock()-t
        times=np.array(record['steps'])[20:,3]
        record['steady_inputs_s']=batch*c['context']/times.mean()
        record['step_ms']=np.percentile(times*1000,[50,95]).tolist()
        record['peak_alloc']=torch.cuda.max_memory_allocated()
        record['peak_reserved']=torch.cuda.max_memory_reserved()
        # Single stream, 20 warmup, 100 timed prefill and step (cache held fixed).
        with torch.no_grad():
            tokens=X[:1]
            _,state=net(tokens)
            for label,fn in [('prefill',lambda:net(tokens)),('step',lambda:net.step(tokens[:,0],state))]:
                samples=[]
                for j in range(120):
                    sync();t=clock();fn();sync()
                    samples.append((clock()-t)*1000)
                record[label+'_ms']=np.percentile(samples[20:],[50,95]).tolist()
        record['status']='complete'
        print(run_id,record['curves'][-1],flush=True)
    except BaseException:
        record.update(status='failed',trace=traceback.format_exc())
        raise
    finally:
        record['wall_s']=clock()-start
        tmp=path.with_suffix('.json.tmp')
        tmp.write_text(json.dumps(record,indent=1))
        tmp.replace(path)

if __name__=='__main__':
    torch.backends.cuda.matmul.allow_tf32=False
    torch.use_deterministic_algorithms(True)
    root=Path(sys.argv[1]); root.mkdir(parents=True,exist_ok=True)
    for task in sys.argv[2:]:
        c=protocol[task]
        for i,seed in enumerate(c['seed']):
            for kind in c['models'][i:]+c['models'][:i]:run(task,kind,seed,root)

