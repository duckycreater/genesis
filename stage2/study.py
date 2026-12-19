import sys,json,time,random,traceback
from pathlib import Path
from train import torch,np,git,optimizer,update,checkpoint,protocol,lm_data,sha,digest
from .tasks import cfg,build,families
from .candidates import make
from torch.nn import functional as F

def products(net,c,kind,last):
    # Use actual layer widths, dense projections and inclusive scan pairing counts.
    t,d=c['context'],c['d']
    pairs=sum(t-2**i for i in range((t-1).bit_length()))
    mac=0
    for block in net.blocks:
        mac+=t*sum(p.numel() for p in block.parameters() if p.ndim==2 and p is not getattr(block.mix,'center',None))
        if kind=='B01':mac+=d*t*(t+1)
        elif kind in ('S','A'):mac+=d*(2*pairs+t)
        else:
            mac+=d*(20*pairs+4*t)
            if kind in ('Center','N','Ncap','Nloose'):mac+=16*t*d
            if kind in ('Center','Map'):mac+=4*t*d
    return 6*c['batch']*(mac+d*c['vocab']*(1 if last else t))

@torch.no_grad()
def scores(net,dev,last):
    keys=list(dev)
    X=torch.cat([dev[k][0] for k in keys])
    Y=torch.cat([dev[k][1] for k in keys])
    metrics=[]
    batch=384 if last else 20
    for x,y in zip(X.split(batch),Y.split(batch)):
        z=net(x,last=last)[0]
        losses=F.cross_entropy(z.flatten(0,1),y.flatten(),reduction='none')
        metrics.append(torch.stack((losses,(z.argmax(-1)==y).flatten()),-1))
    values=torch.cat(metrics).reshape(len(keys),-1,2).mean(1).cpu().numpy()
    assert np.isfinite(values).all()
    return dict(zip(keys,values.tolist()))

def timing(fn,warm=20,n=100):
    samples=[]
    for i in range(warm+n):
        torch.cuda.synchronize()
        t=time.perf_counter()
        fn()
        torch.cuda.synchronize()
        if i>=warm:samples.append((time.perf_counter()-t)*1000)
    return np.percentile(samples,[50,95]).tolist()

def fit(root,mode,kind,seed,c,raw,dev,fp):
    last=mode!='lm'
    sync=torch.cuda.synchronize
    now=time.perf_counter
    start=now()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    torch.manual_seed(seed);random.seed(seed);np.random.seed(seed)
    path=root/f'{kind}-{seed}.json'
    r=dict(mode=mode,kind=kind,seed=seed,config=c,data_sha=fp,revision=git(),curves=[],steps=[])
    try:
        net=make(kind,c['d'],c['depth'],c['vocab'],match=last).cuda()
        opt=optimizer(net,c['lr'])
        r['params']=sum(p.numel() for p in net.parameters())
        r['flop_per_update']=products(net,c,kind,last)
        batch=c['batch']
        X,Y=(torch.tensor(z,dtype=torch.long,device='cuda').reshape(c['steps'],batch,-1) for z in raw)
        validation={k:tuple(torch.tensor(z,dtype=torch.long,device='cuda') for z in ab) for k,ab in dev.items()}
        sync();r['setup_s']=now()-start
        elapsed=0
        for i in range(c['steps']+1):
            if i:
                sync();t=now()
                loss,norm=update(net,opt,X[i-1],Y[i-1],i,c,last)
                sync();dt=now()-t
                elapsed+=dt
                r['steps'].append([i,loss,norm,dt])
            if i in c['checkpoints']:
                t=now()
                result=scores(net,validation,last)
                r['curves'].append(dict(step=i,train_s=elapsed,dev=result,eval_s=now()-t))
                if i==c['steps'] or i==c['steps']//2:
                    t=now()
                    r['checkpoint']=checkpoint(path.with_suffix('.pt'),net,opt,dict(kind=kind,seed=seed,config=c,step=i,data_sha=fp,revision=r['revision']))
                    r['curves'][-1]['save_s']=now()-t
        r['peak_bytes']=torch.cuda.max_memory_allocated()
        with torch.no_grad():
            tokens=X[0,:1]
            _,state=net(tokens)
            r['prefill_ms']=timing(lambda:net(tokens))
            r['decode_ms']=timing(lambda:net.step(tokens[:,0],state))
            if seed==103:
                x=net.embed(X[0])
                v=X[0]>=0
                block=net.blocks[0]
                r['block_ms']=timing(lambda:block(x,v,~v,None,True,False))
                r['mixer_ms']=timing(lambda:block.mix(x,v,~v,None,kind=='B01'))
        r['status']='complete'
        print(kind,seed,r['params'],round(elapsed,2),np.mean([v[1 if last else 0] for v in result.values()]),flush=True)
    except BaseException:
        r.update(status='failed',error=traceback.format_exc())
        raise
    finally:
        r['wall_s']=now()-start
        tmp=path.with_suffix('.tmp')
        tmp.write_text(json.dumps(r,indent=1))
        tmp.replace(path)

def run(root,mode):
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32=False
    c=cfg.copy();seeds=c['seeds'];models=c['models']
    if mode=='lm':
        c=protocol['lm'].copy();seeds=[103,211];models=['B01','A','N','Center','Ncap','Nloose']
        c.update(models=models,seed=seeds,manifest=digest(Path('DATA_MANIFEST.json')))
    elif mode=='pilot':
        seeds=[101]
        c.update(steps=64,checkpoints=[0,32,64],seeds=seeds)
    elif mode!='mixed':raise ValueError(mode)
    for i,seed in enumerate(seeds):
        if mode=='lm':
            pair,dev=lm_data(c,seed)
            fp=sha(b''.join(z.tobytes() for xy in [pair,*dev.values()] for z in xy))
        else:pair,dev,fp=build(seed,c['steps'])
        order=models[i:]+models[:i]
        for kind in order:fit(root,mode,kind,seed,dict(c,clip=1e6 if kind=='Nloose' else 1.),pair,dev,fp)

if __name__=='__main__':run(Path(sys.argv[1]),sys.argv[2])
