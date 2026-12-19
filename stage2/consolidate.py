"""Post-hoc controls. Only training predictions can name clusters. K=6 given."""
import csv,sys,time,json
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from train import state_data,table,git
from .replay import saved,registry
from .horizon import inputs,lengths

def nearest(h,c):
    return (F.normalize(h,dim=-1)@F.normalize(c,dim=-1).T).argmax(-1)

def cluster(h,seed):
    rng=torch.Generator().manual_seed(seed)
    c=h[torch.randperm(len(h),generator=rng)[:6]]
    prev=None
    for i in range(100):
        a=nearest(h,c)
        if prev is not None and torch.equal(a,prev):break
        prev=a
        c=torch.stack([h[a==j].mean(0) if (a==j).any() else c[j] for j in range(6)])
    return c,nearest(h,c)

def transitions(net,c):
    ids=torch.arange(1,7).repeat(7)[:,None]
    initial=torch.cat([c,c.new_zeros(1,c.size(1))]).reshape(7,16,4).repeat_interleave(6,0)
    layer=net.blocks[0]
    v=layer.mix(layer.norm(net.embed(ids)),ids>0,ids<0,initial,False)[1]
    return nearest(v.flatten(1),c).reshape(7,6)

def snapped(net,c,m,x,start):
    z=torch.full((len(x),),start)
    path=[]
    for op in x.T:
        z=m[z,op-1]
        path.append(z)
    path=torch.stack(path,1)
    pred=[]
    for a,b in zip(x.split(16),path.split(16)):
        def hook(layer,args,out):
            h=c[b]
            return h,h[:,-1].reshape(len(a),16,4)
        handle=net.blocks[0].mix.register_forward_hook(hook)
        try:pred.append(net(a)[0].argmax(-1)-8)
        finally:handle.remove()
    return path,torch.cat(pred)

@torch.no_grad()
def main(root):
    root.mkdir(parents=True)
    torch.set_num_threads(4)
    start=time.perf_counter()
    truth=torch.LongTensor(table)
    with (root/'controls.csv').open('x',newline='') as f,(root/'snap.csv').open('x',newline='') as stream:
        w=csv.writer(f)
        w.writerow('model train_correct method repeat names correct_cells zero_first purity'.split())
        s=csv.writer(stream)
        s.writerow('model start length table_acc net_acc net_exact'.split())
        for r in registry():
            if r['kind']!='N' or r['task'] not in ('short','terminal'):continue
            net=saved(r)
            (samples,gold),_=state_data(r['config'],r['seed'])
            rows,idx=np.unique(samples,axis=0,return_index=True)
            y=torch.LongTensor(gold[idx,-1])-8
            logits,state=net(torch.LongTensor(rows))
            h=state[0].flatten(1)
            names=logits[:,-1].argmax(1)-8
            assert names.min()>=0 and names.max()<6 and len(names.unique())==6
            def record(c,method,rep=0,mapping=torch.arange(6)):
                m=transitions(net,c)
                purity=float((mapping[nearest(h,c)]==y).double().mean())
                cells=int((mapping[m[:6]]==truth[mapping]).sum()) if len(mapping.unique())==6 else ''
                w.writerow([r['id'],float((names==y).double().mean()),method,rep,len(mapping.unique()),cells,
                            int((mapping[m[6]]==truth[0]).sum()),purity])
                return m
            means=torch.stack([h[names==j].mean(0) for j in range(6)])
            m=record(means,'pred')
            for rep in range(20):
                c,a=cluster(h,1301+rep)
                mapping=torch.stack([names[a==j].bincount(minlength=6).argmax() for j in range(6)])
                record(c,'cluster',rep,mapping)
                gen=torch.Generator().manual_seed(1301+rep)
                subsets=[v[torch.randperm(len(v),generator=gen)] for v in [h[names==j] for j in range(6)]]
                for k in (1,4,16):
                    record(torch.stack([v[:k].mean(0) for v in subsets]),'pred'+str(k),rep)
            x,target=inputs(r['config'])
            for init in (0,6):
                path,pred=snapped(net,means,m,x,init)
                for n in lengths:
                    s.writerow([r['id'],'identity' if init==0 else 'zero',n,
                       float((path[:,n-1]==target[:,n-1]).double().mean()),
                       float((pred[:,n-1]==target[:,n-1]).double().mean()),
                       float((pred[:,:n]==target[:,:n]).all(1).double().mean())])
            print(r['id'],m.tolist(),flush=True)
    (root/'meta.json').write_text(json.dumps(dict(seconds=time.perf_counter()-start,revision=git(),cloud_usd=0)))

if __name__=='__main__':main(Path(sys.argv[1]))
