"""Supervised offline extraction from frozen layer one. Zero initial group state.
A correct decoded action on every state is sufficient for exact repeated lookup.
Do not use these additional state labels as evidence for unsupervised discovery.
"""
import csv,time,json,sys
from pathlib import Path
import torch
from torch.nn import functional as F
from .horizon import algebra,inputs,lengths
from .replay import registry,saved
from train import git,table

@torch.no_grad()
def run(root):
    root.mkdir(parents=True)
    start=time.perf_counter()
    torch.set_num_threads(2)
    truth=torch.LongTensor(table)
    with (root/'extraction.csv').open('x',newline='') as f:
        w=csv.writer(f)
        w.writerow(['model','layer','correct_cells','identity','inverse','composition','inferred',*lengths])
        for r in registry():
            if r['task'] not in ['short','terminal'] or r['kind'] not in ['N','S','R','B01','A']:continue
            net=saved(r)
            x,y=inputs(r['config'])
            if r['kind']=='B01':continue
            from train import state_data
            import numpy as np
            (samples,gold),_=state_data(r['config'],r['seed'])
            rows,idx=np.unique(samples,axis=0,return_index=True)
            ok=torch.ones(len(rows),4,dtype=torch.bool)
            layer=net.blocks[0]
            h=layer.mix(layer.norm(net.embed(torch.LongTensor(rows))),ok,~ok,None,False)[1]
            states=gold[idx,-1]-8
            centers=torch.stack([h[states==j].mean(0) for j in range(6)])
            ids=torch.arange(1,7).repeat(6)[:,None]
            initial=centers.repeat_interleave(6,dim=0)
            result=layer.mix(layer.norm(net.embed(ids)),ids>0,ids<0,initial,False)[1]
            # Matrix M[current, op] contains the nearest decoded centroid.
            m=(F.normalize(result.flatten(1))@F.normalize(centers.flatten(1)).T).argmax(1).view(6,6)
            inv=(truth==0).long().argmax(1)
            identity=int((m[:,0]==torch.arange(6)).sum())
            inverse=sum(int((m[m[:,i],inv[i]]==torch.arange(6)).sum()) for i in range(6))
            composition=sum(int((m[m[:,i],j]==m[:,truth[i,j]]).sum()) for i in range(6) for j in range(6))
            z=torch.zeros(len(x),dtype=torch.long)
            acc=[]
            for j in range(1024):
                z=m[z,x[:,j]-1]
                if j+1 in lengths:acc.append(float((z==y[:,j]).double().mean()))
            w.writerow([r['id'],1,int((m==truth).sum()),identity,inverse,composition,json.dumps(m.tolist()),*acc])
            print(r['id'],int((m==truth).sum()),composition,acc[-1])
    (root/'meta.json').write_text(json.dumps(dict(seconds=time.perf_counter()-start,revision=git(),cloud_usd=0)))

if __name__=='__main__':run(Path(sys.argv[1]))
