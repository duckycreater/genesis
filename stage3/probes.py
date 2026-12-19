"""Frozen language retrieval, memory interventions and state diagnostics."""
from .study import torch,np,time,json,Path,digest,make,lm_data,F,cfg,sys,git
from .structural import build
import pandas as pd

def loaded(p):
    r=json.loads(p.read_text());c=r['config']
    net=make(r['kind'],c['d'],c['depth'],c['vocab'])
    ck=p.with_suffix('.pt')
    assert digest(ck)==r['checkpoint']
    a=torch.load(ck,map_location='cpu',weights_only=True)
    assert a['meta']['data_sha']==r['data_sha'] and a['meta']['step']==c['steps']
    assert all(int(x['step'])==c['steps'] for x in a['opt']['state'].values())
    net.load_state_dict(a['model'])
    return net.eval(),r

def hidden(net,x):
    z=net.embed(torch.LongTensor(x))
    for layer in net.blocks:z,_=layer(z,z[...,0].isfinite(),z[...,0].isnan(),None,True,False)
    return net.norm(z).double()

def lm(net,r,prefix,rows,lagged):
    (x,_),dev=lm_data(r['config'],r['seed'])
    x=x[:320]
    classes=np.bincount(x.flatten()).argsort()[-32:][::-1].copy()
    ix=torch.full((8192,),-1);ix[classes]=torch.arange(32)
    def features(a):
        return torch.cat([hidden(net,b) for b in np.array_split(a,max(1,len(a)//40))])
    train=features(x)
    feats={key:features(v) for key,(v,_) in dev.items()}
    for lag in (0,1,8,32):
        def subset(h,a):
            targets=ix[a[:,:64-lag]]
            keep=targets>=0
            return h[:,lag:][keep],targets[keep]
        a,b=subset(train,x)
        m=a.mean(0);a=a-m
        y=F.one_hot(b,32).double();bias=y.mean(0)
        w=torch.linalg.solve(a.T@a+torch.eye(64),a.T@(y-bias))
        for key,h in feats.items():
            z,t=subset(h,dev[key][0])
            acc=(((z-m)@w+bias).argmax(1)==t).double().mean()
            lagged.append(dict(**prefix,domain=key,lag=lag,acc=float(acc),majority=float((t==bias.argmax()).double().mean()),n=len(t)))
    for key,(v,g) in dev.items():
        for end in (31,47,63):
            a=torch.LongTensor(v[:,:end+1]);b=torch.LongTensor(g[:,end])
            old=(a[:,:-8]==b[:,None]).any(1)&~(a[:,-8:]==b[:,None]).any(1)
            for treatment,ids in [('full',a),('tail8',a[:,-8:]),('self',a[:,-1:]),('reverse',torch.cat([a[:,:-1].flip(1),a[:,-1:]],1))]:
                loss=F.cross_entropy(net(ids,last=True)[0][:,0],b,reduction='none')
                rows.append(dict(**prefix,domain=key,end=end,treatment=treatment,nll=float(loss.mean()),old_n=int(old.sum()),old_sum=float(loss[old].sum())))

def reroute(net,method):
    def hook(layer,args,out):
        x=args[0]
        z=layer.project(x)
        v,g=z[...,:2*layer.d].chunk(2,-1)
        if method=='off':return v,None
        key=layer.address(z[...,2*layer.d:])
        lag=F.pad(key[:,:-1],(0,0,1,0))
        if method=='uniform':key=torch.ones_like(key)/layer.r
        if method=='uniform':lag=F.pad(key[:,:-1],(0,0,1,0))
        if method=='misread':key=key.roll(1,-1)
        if method=='latest':
            # Hard addresses only. Preserve the one-write gain 1/2 from the trained mixer.
            i=torch.arange(x.size(1))
            match=((key@lag.transpose(1,2))>.5).tril()
            idx=(match.long()*(i+1)).amax(-1)
            read=F.pad(v,(0,0,1,0))[torch.arange(len(v))[:,None],idx]*.5
        else:
            buf=(lag.unsqueeze(-1)*F.pad(v,(0,1),value=1.).unsqueeze(-2)).cumsum(1)
            a=(buf*key.unsqueeze(-1)).sum(-2)
            read=a[...,:-1]/(1+a[...,-1:])
        return v+g.sigmoid()*read,None
    return [b.mix.register_forward_hook(hook) for b in net.blocks]

@torch.no_grad()
def run(root):
    root.mkdir(parents=True)
    torch.set_num_threads(3);start=time.perf_counter()
    ctx=[];lags=[];routing=[];effect=[];ages=[]
    for folder in ['language','mixed']:
        for p in sorted((root.parent/folder).glob('*-???.json')):
            net,r=loaded(p)
            kind=r['kind'];seed=r['seed'];label=dict(kind=kind,seed=seed)
            if folder=='language':
                lm(net,r,label,ctx,lags)
                dev=lm_data(r['config'],seed)[1]
            else:dev=build(seed,r['config'])[1]
            memory=kind in ['Soft','Hard']
            for name,(x,y) in dev.items():
                a,b=torch.LongTensor(x),torch.LongTensor(y)
                if memory:
                    h=net.embed(a)
                    for i,layer in enumerate(net.blocks):
                        raw=layer.mix.project(layer.norm(h))[...,2*h.size(-1):]
                        soft=raw.softmax(-1)
                        q=soft.argmax(-1)
                        usage=q.flatten().bincount(minlength=8).float()/q.numel()
                        key_n=len(q[:,1:9:2].unique()) if name.startswith(('binding','graph')) else None
                        routing.append(dict(**label,task=name,layer=i,dead=int((usage==0).sum()),peak=float(usage.max()),
                            effective=float((-(usage*usage.clamp_min(1e-12).log()).sum()).exp()),
                            confidence=float(soft.amax(-1).mean()),distinct_keys=key_n))
                        h=layer(h,a>0,a<0,None,True,False)[0]
                for method in (['original','off','uniform','misread']+(['latest'] if kind=='Hard' and folder=='mixed' else []) if memory else ['original']):
                    handles=reroute(net,method) if method!='original' else []
                    try:
                        z=net(a,last=folder=='mixed')[0]
                        loss=F.cross_entropy(z.flatten(0,1),b.flatten())
                        pred=z.argmax(-1)
                        effect.append(dict(**label,task=name,method=method,nll=float(loss),accuracy=float((pred==b).float().mean())))
                        if name.startswith(('binding','recall')):
                            keys=a[:,1:-1:2]==a[:,-1:]
                            age=keys.flip(1).long().argmax(1)
                            for j in range(7):
                                keep=age==j
                                if keep.any():ages.append(dict(**label,task=name,method=method,age=j,n=int(keep.sum()),correct=int((pred[keep]==b[keep]).sum())))
                    finally:
                        for handle in handles:handle.remove()
            print(p.stem,round(time.perf_counter()-start,2),flush=True)
        for key,arr in [('context',ctx),('lag',lags),('routing',routing),('effects',effect),('ages',ages)]:
            pd.DataFrame(arr).to_csv(root/(key+'.csv'),index=False)
    (root/'meta.json').write_text(json.dumps(dict(seconds=time.perf_counter()-start,revision=git())))
if __name__=='__main__':run(Path(sys.argv[1]))
