"""S3 diagnostics on fresh extensions of the 192 public short-dev problems."""
import sys,json,copy,csv
from pathlib import Path
import torch
import numpy as np
from torch.nn import functional as F
from train import state_data,table,sha
from models import scan,apply
from .replay import saved,registry

lengths=[4,8,16,32,64,128,256,512,1024]
def inputs(c):
    base=state_data(c,19)[1]['4'][0]
    x=np.concatenate((base,np.random.default_rng(962017).integers(1,7,(len(base),1020))),1)
    y=np.zeros_like(x)
    for i in range(1024):y[:,i]=table[y[:,i-1],x[:,i]-1]
    return torch.LongTensor(x),torch.LongTensor(y)

def forward(net,x,mode='standard',grad=False):
    z=net.embed(x)
    first=z
    ok=torch.ones_like(x,dtype=torch.bool)
    hs=[]
    for layer in net.blocks:
        a,u=layer.mix.factors(layer.norm(z),ok,~ok)
        if mode=='unit':
            a=a/(a.norm(dim=(-1,-2),keepdim=True)/2).clamp_min(1e-12)
        if mode=='standard':a,u=a.double(),u.double()
        h=scan(a,u,torch.zeros_like(u[:,0])).to(z.dtype).flatten(2)
        hs.append(h)
        z=z+layer.out(h)
        l,r=layer.up(layer.norm2(z)).chunk(2,-1)
        z=z+layer.down(F.silu(l)*r)
    logits=F.linear(net.norm(z),net.embed.weight)
    return logits,hs,first

@torch.no_grad()
def algebra(net,c,seed):
    layer=net.blocks[0]
    ids=torch.arange(1,7)[None]
    ok=torch.ones_like(ids,dtype=torch.bool)
    a,u=layer.mix.factors(layer.norm(net.embed(ids)),ok,~ok)
    a,u=a[0],u[0]
    rho=a.norm(dim=(-2,-1))/2
    q=a/rho[...,None,None]
    train,_=state_data(c,seed)
    rows,idx=np.unique(train[0],axis=0,return_index=True)
    z=forward(net,torch.LongTensor(rows))[1][0][:,-1]
    y=torch.LongTensor(train[1][idx,-1])-8
    proto=torch.stack([z[y==i].mean(0) for i in range(6)])
    ref=proto.view(6,16,4)
    def step(j,h):return apply(a[j][None],h)+u[j]
    rel=lambda l,r:float((l-r).norm()/ref.norm())
    ids=torch.tensor(table,dtype=torch.long)
    inv=(ids==0).long().argmax(-1)
    eye=torch.eye(4)
    product=[(i,j) for i in range(6) for j in range(6)]
    noncomm=[(i,j) for i,j in product if ids[i,j]!=ids[j,i]]
    # Compare the learned affine action with exact right-to-left application,
    # in the basis of training centroids, avoiding a coordinate identification.
    d=dict(identity=rel(step(0,ref),ref),
           inverse=np.mean([rel(step(inv[i],step(i,ref)),ref) for i in range(6)]),
           composition=np.mean([rel(step(j,step(i,ref)),step(ids[i,j],ref)) for i,j in product]),
           action=np.mean([rel(step(i,ref),ref[ids[:,i]]) for i in range(6)]),
           noncomm_gap=np.mean([rel(step(j,step(i,ref)),step(i,step(j,ref))) for i,j in noncomm]),
           orth_q=float((q.mT@q-eye).norm(dim=(-2,-1)).max()),
           orth_a=float((a.mT@a-eye).norm(dim=(-2,-1)).mean()),
           rho_min=float(rho.min()),rho_mean=float(rho.mean()),rho_max=float(rho.max()))
    return proto,rho,d

def gradients(net,x,y):
    # Gradient of the correct logit avoids the floor of saturated cross-entropy.
    logit,_,emb=forward(net,x)
    score=logit[:,-1].gather(1,y[:,-1:]+8).sum()
    g=torch.autograd.grad(score,emb)[0]
    assert g.isfinite().all()
    return float(g[:,0].norm(dim=-1).mean()),float(g[:,-1].norm(dim=-1).mean())

def main(root):
    torch.set_num_threads(4)
    for r in registry():
        if r['kind']!='N' or r['task'] not in ['short','terminal']:continue
        name=r['id']
        net=saved(r)
        dbl=copy.deepcopy(net).double()
        x,y=inputs(r['config'])
        proto,rho,summary=algebra(net,r['config'],r['seed'])
        summary['data_sha']=sha(x.numpy().tobytes()+y.numpy().tobytes())
        (root/(name+'.json')).write_text(json.dumps(summary,indent=2))
        print(name,summary,flush=True)
        out=[]
        with torch.no_grad():
            for a,b in zip(x.split(16),y.split(16)):
                z,h,_=forward(net,a)
                z32=forward(net,a,'fp32')[0]
                z64=forward(dbl,a)[0]
                unit=forward(net,a,'unit')[0]
                if not out:torch.testing.assert_close(z,net(a)[0])
                target=b+8
                pred=z.argmax(-1)
                success=pred==target
                pos=torch.tensor(lengths)-1
                state=h[0][:,pos]
                sim=F.normalize(state,dim=-1)@F.normalize(proto,dim=-1).T
                angle=sim.gather(2,b[:,pos,None]).squeeze(-1).clamp(-1,1).acos().rad2deg()
                out.append(torch.stack([success[:,pos],success.cummin(1).values[:,pos],
                     (success.cumsum(1)[:,pos]-success[:,pos].long())/pos,
                     sim.argmax(-1)==b[:,pos],angle,state.norm(dim=-1),
                     (state-proto[b[:,pos]]).norm(dim=-1)/proto[b[:,pos]].norm(dim=-1),
                     rho[a-1].double().log().cumsum(1)[:,pos].amax(-1).exp(),
                     (z32.argmax(-1)==target)[:,pos],(z64.argmax(-1)==target)[:,pos],
                     (z64.argmax(-1)!=pred)[:,pos],(z32.argmax(-1)!=pred)[:,pos],
                     (z64-z).abs().amax(-1)[:,pos],(unit.argmax(-1)==target)[:,pos]],-1))
        vals=torch.cat(out).numpy()
        np.savez_compressed(root/(name+'.npz'),values=vals)
        with (root/(name+'.csv')).open('x',newline='') as f:
            w=csv.writer(f)
            w.writerow('length final exact_path intermediate prototype_accuracy angle_deg norm relative_drift max_block_retention pure32 pure64 disagree64 disagree32 mean_max_logit_delta64 unit_scale first_grad last_grad'.split())
            for n,row in zip(lengths,vals.mean(0)):
                w.writerow([n,*row,*gradients(net,x[:4,:n],y[:4,:n])])
        print(name,vals[:,:,0].mean(0),flush=True)

if __name__=='__main__':main(Path(sys.argv[1]))

