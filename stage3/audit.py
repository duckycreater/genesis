"""Rebuild the extraction directly from saved weights. No Stage 2 routines."""
from pathlib import Path
import os
os.environ['OMP_NUM_THREADS']='2'
os.environ['OPENBLAS_NUM_THREADS']='1'
from train import torch,np,Model,state_data,digest,git
from torch.nn import functional as F
import sys,json,time,itertools
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score as ari
from threadpoolctl import threadpool_limits
import pandas as pd

def oracle(x):
    p=np.array(list(itertools.permutations(range(3))))
    s=np.tile(p[0],(len(x),1))
    path=[]
    for op in x.T:
        s=np.take_along_axis(p[op],s,axis=1)
        path.append((s[:,None]==p).all(2).argmax(1))
    return np.stack(path,1)

def direct(net):
    l=net.blocks[0]
    x=l.norm(net.embed(torch.arange(1,8)))
    v,w=[F.normalize(q.reshape(7,16,4),dim=-1) for q in l.mix.vec(x).chunk(2,-1)]
    u=l.mix.u(x).reshape(7,16,4)
    rho=l.mix.scale(x).sigmoid().unsqueeze(-1)
    def step(h,op):
        h=h.reshape(-1,16,4)
        for axis in [v[op],w[op]]:h=h-2*(h*axis).sum(-1,keepdim=True)*axis
        return (rho[op]*h+u[op]).flatten(1)
    return step

def assign(h,c):
    return (F.normalize(h)@F.normalize(c).T).argmax(1)

def residual(net,x,s):
    block=net.blocks[0]
    z=net.embed(x)+block.out(s)
    l,r=block.up(block.norm2(z)).chunk(2,-1)
    return z+block.down(F.silu(l)*r)

def scores(net,x,c,path):
    # Replay the unmodified downstream network with a direct first-block substitution.
    guesses=[];margins=[]
    for a,b in zip(x.split(16),path.split(16)):
        z=residual(net,a,c[b])
        z,_=net.blocks[1](z,a>0,a<0,None,False,False)
        logits=net.norm(z)@net.embed.weight.T
        guesses.append(logits.argmax(-1)-8)
        v=logits.topk(2).values
        margins.append(v[:,:,0]-v[:,:,1])
    return torch.cat(guesses).numpy(),torch.cat(margins).numpy()

@torch.no_grad()
def run(root):
    start=time.perf_counter()
    torch.set_num_threads(4)
    root.mkdir(parents=True)
    registry=[json.loads(s) for s in Path('EXPERIMENT_REGISTRY.jsonl').read_text().splitlines()]
    truth=oracle(np.array(list(itertools.product(range(6),repeat=2))))[:,-1].reshape(6,6)
    summary=[];vq=[];errors=[]
    for r in registry:
        if r['kind']!='N' or r['task'] not in ['short','terminal']:continue
        name=r['id']
        p=Path(r['raw']).with_suffix('.pt')
        assert digest(p)==r['checkpoint']
        net=Model('N',64,2,16).eval()
        net.load_state_dict(torch.load(p,map_location='cpu',weights_only=True)['model'])
        (a,_),d=state_data(r['config'],r['seed'])
        rows=torch.LongTensor(np.unique(a,axis=0))
        gt=oracle(rows.numpy()-1)[:,-1]
        f=direct(net)
        h=torch.zeros(len(rows),64)
        for op in rows.T:h=f(h,op-1)
        logits,s=net(rows)
        torch.testing.assert_close(h,s[0].flatten(1),rtol=1e-4,atol=1e-5)
        labels=logits[:,-1].argmax(1).numpy()
        pred=np.unique(labels,return_inverse=True)[1]
        last=rows[:,-1].numpy()
        extra=torch.arange(1,7).repeat(len(rows))[:,None]
        future=net(torch.cat([rows.repeat_interleave(6,dim=0),extra],1),last=True)[0][:,0].argmax(1).reshape(len(rows),6)
        sig=np.unique(future.numpy(),axis=0,return_inverse=True)[1]
        def means(q):return torch.stack([h[q==i].mean(0) for i in np.unique(q)])
        c=means(pred)
        op=torch.arange(6).repeat(len(c))
        def get_table(z):
            return assign(f(z.repeat_interleave(6,0),op),z).reshape(-1,6)
        m=get_table(c)
        first=assign(f(torch.zeros(6,64),torch.arange(6)),c)
        unseen=assign(f(c,torch.full((len(c),),6)),c)
        # Score all counterfactual meanings of a never-input token, after fitting.
        uacc=[float((unseen.numpy()==t).mean()) for t in truth.T]
        pair=torch.tensor(list(itertools.product(range(6),repeat=3)))
        i,j,k=pair.T
        macro=assign(f(f(c[i],j),k),c).numpy()
        want=truth[truth[i,j],k]
        facts=dict(model=name,names=len(c),pred_gold_ari=ari(pred,gt),correct=int((m.numpy()==truth).sum()),
            supervised=int((get_table(means(gt)).numpy()==truth).sum()),first=int((first.numpy()==truth[0]).sum()),
            future_classes=len(np.unique(sig)),future_ari=ari(sig,gt),macro=int((macro==want).sum()),unseen_mean=np.mean(uacc),
            unseen_best=max(uacc),unseen_worst=min(uacc),table=json.dumps(m.tolist()))
        for method,z in [('raw',h),('unit',F.normalize(h)),('remove_last',h-means(last)[last-1]+h.mean(0)),('pred',h)]:
            a=z.numpy()
            prev=None
            for rep in range(1 if method=='pred' else 20):
                q=pred if method=='pred' else KMeans(n_clusters=6,n_init=1,random_state=300+rep).fit_predict(a)
                center=means(q)
                mapping=np.array([np.bincount(pred[q==j]).argmax() for j in range(len(center))])
                mt=get_table(center).numpy()
                vq.append(dict(model=name,method=method,rep=rep,answer_ari=ari(gt,q),last_ari=ari(last,q),
                    stability=ari(prev,q) if prev is not None else np.nan,live=len(center),names=len(set(mapping)),
                    sse=float(((h-center[q])**2).sum()/((h-h.mean(0))**2).sum()),
                    exact=len(set(mapping))==6 and np.array_equal(mapping[mt],truth[mapping])))
                prev=q
        xx=np.concatenate([d['4'][0],np.random.default_rng(962017).integers(1,7,(192,1020))],1)
        gold=oracle(xx-1)
        path=[first[xx[:,0]-1]]
        for col in xx[:,1:].T:path.append(m[path[-1],col-1])
        path=torch.stack(path,1)
        out,margin=scores(net,torch.LongTensor(xx),c,path)
        ok=out==gold
        facts.update(final=ok[:,-1].mean(),whole=ok.all(1).mean(),total_wrong=int((~ok).sum()),
                     wrong_table=int((path.numpy()!=gold).sum()),readout_disagrees=int((path.numpy()!=out).sum()))
        if r['task']=='short':
            for row,t in np.argwhere(~ok):
                errors.append(dict(model=name,row=row,position=t+1,op=xx[row,t]-1,state=gold[row,t],pred=out[row,t],margin=margin[row,t]))
        summary.append(facts)
        print(name,facts['correct'],facts['total_wrong'],facts['whole'],flush=True)
        for filename,rec in [('audit',summary),('quantization',vq),('errors',errors)]:
            pd.DataFrame(rec).to_csv(root/(filename+'.csv'),index=False)
    (root/'meta.json').write_text(json.dumps(dict(seconds=time.perf_counter()-start,revision=git())))
if __name__=='__main__':
    with threadpool_limits(limits=2):run(Path(sys.argv[1]))
