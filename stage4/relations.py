"""Causal equality relations over valid token positions. One-based links, zero is missing."""
from train import torch,Model
from torch import nn
from torch.nn import functional as F
from stage3.memory import make as baseline

kinds=('Route','Uniform','Random','Follow','Role')

def edges(ids,v,r,n):
    # old tokens crossed by a reset must not be read
    seg=r.long().cumsum(1)
    t=ids.size(1)
    pos=torch.arange(1,t+1,device=ids.device)
    alive=(seg[:,-n:,None]==seg[:,None,:])&v[:,None,:]
    past=alive&(pos[None,:]<pos[-n:,None])
    eq=(ids[:,-n:,None]==ids[:,None,:])&past
    previous=(past*pos).amax(-1)
    match=(eq*pos).amax(-1)
    nxt=alive&(pos>match[...,None])&(pos<=pos[-n:,None])
    successor=torch.where(nxt,pos,t+1).amin(-1)
    successor=torch.where((match==0)|(successor>t),0,successor)
    return torch.stack((previous,match,successor),-1)

def gather(v,idx):
    b,n,p=idx.shape
    return F.pad(v,(0,0,1,0)).gather(1,idx.reshape(b,n*p,1).expand(-1,-1,v.size(-1))).reshape(b,n,p,-1)

class Relation(Model):
    def __init__(self,kind,d,depth,vocab):
        nn.Module.__init__(self)
        base=baseline('Delay',d,depth,vocab)
        self.embed,self.blocks,self.norm=base.embed,base.blocks,base.norm
        self.kind=kind
        for layer in self.blocks:
            if kind=='Role':
                layer.roles=nn.Parameter(torch.randn(3,3)*(.2/d**.5))
            if kind in ['Route','Random']:
                w=torch.empty(3,d)
                nn.init.xavier_uniform_(w)
                if kind=='Random':layer.register_buffer('control',w)
                else:layer.control=nn.Parameter(w)

    def forward(self,ids,valid=None,reset=None,state=None,serial=False,last=False):
        if ids.size(1)==0:raise ValueError('empty')
        if valid is None:valid=torch.ones_like(ids,dtype=torch.bool)
        if reset is None:reset=torch.zeros_like(valid)
        elif (reset & ~valid).any():raise ValueError('reset on pad')
        if serial:
            out=[]
            for a,b,c in zip(ids.split(1,1),valid.split(1,1),reset.split(1,1)):
                y,state=self(a,b,c,state)
                out.append(y)
            return (out[-1] if last else torch.cat(out,1)),state
        x=self.embed(ids)
        n=ids.size(1)
        if state is not None:
            ids,valid,reset=(torch.cat([p,q],1) for p,q in zip(state[:3],[ids,valid,reset]))
        idx=edges(ids,valid,reset,n)
        new=[ids,valid,reset]
        for i,layer in enumerate(self.blocks):
            z=layer.norm(x)
            v,g=layer.mix.project(z).chunk(2,-1)
            bank=v if state is None else torch.cat([state[i+3],v],1)
            new.append(bank)
            if self.kind=='Follow':
                read=gather(bank,idx[:,:,2:]).squeeze(2)
            else:
                vals=gather(bank,idx)
                if self.kind=='Uniform':read=vals.mean(2)
                else:
                    if self.kind=='Role':
                        # No content supplied to the selector. Match absent, remote or adjacent.
                        role=(idx[:,:,1]>0).long()*(1+(idx[:,:,1]==idx[:,:,0]).long())
                        w=F.embedding(role,layer.roles*z.size(-1)**.5).softmax(-1)
                    else:w=F.linear(z,layer.control).softmax(-1)
                    read=(vals*w[...,None]).sum(2)
            x=x+layer.out(v+g.sigmoid()*read)
            l,r=layer.up(layer.norm2(x)).chunk(2,-1)
            x=x+layer.down(F.silu(l)*r)
        if last:x=x[:,-1:]
        return F.linear(self.norm(x),self.embed.weight),new

def make(kind,d,depth,vocab,match=True):
    return Relation(kind,d,depth,vocab) if kind in kinds else baseline(kind,d,depth,vocab)
