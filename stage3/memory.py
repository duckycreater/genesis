"""Compare a one-step gated delay with soft and quantized transition memories."""
from train import torch,Model
from torch import nn
from torch.nn import functional as F

class Memory(nn.Module):
    def __init__(self,d,kind):
        super().__init__()
        self.kind,self.d,self.r=kind,d,8
        self.project=nn.Linear(d,2*d+(0 if kind=='Delay' else self.r),bias=False)

    def address(self,x):
        soft=x.softmax(-1)
        if self.kind=='Hard':
            hot=torch.zeros_like(soft).scatter_(-1,soft.argmax(-1,keepdim=True),1.)
            return soft+(hot-soft).detach()
        return soft

    def dense(self,x,state):
        b,n,d=x.shape
        z=self.project(x)
        v,g=z[...,:2*d].chunk(2,-1)
        key=v if self.kind=='Delay' else self.address(z[...,2*d:])
        prev=key.new_zeros(b,1,key.size(-1)) if state is None else state[0]
        lag=torch.cat([prev,key[:,:-1]],1)
        last=key[:,-1:].clone()
        if self.kind=='Delay':return v+g.sigmoid()*lag,(last,)
        # A token writes its value under the preceding address. Inclusive read is causal.
        write=lag.unsqueeze(-1)*F.pad(v,(0,1),value=1.).unsqueeze(-2)
        buf=write.cumsum(1)
        if state is not None:buf=buf+state[1]
        result=(buf*key.unsqueeze(-1)).sum(-2)
        read=result[...,:-1]/(result[...,-1:]+1.)
        return v+g.sigmoid()*read,(last,buf[:,-1:].clone())

    def forward(self,x,valid,reset,state,serial):
        if not serial and bool((valid & ~reset).all()):return self.dense(x,state)
        ys=[]
        for t in range(x.size(1)):
            if state is not None:
                state=tuple(v.masked_fill(reset[:,t].reshape(-1,*([1]*(v.ndim-1))),0.) for v in state)
            y,proposal=self.dense(x[:,t:t+1],state)
            if state is None:state=tuple(torch.zeros_like(v) for v in proposal)
            state=tuple(torch.where(valid[:,t].reshape(-1,*([1]*(a.ndim-1))),a,b) for a,b in zip(proposal,state))
            ys.append(y)
        return torch.cat(ys,1),state

def make(kind,d,depth,vocab,match=True):
    net=Model(kind if kind in ('A','B01') else 'A',d,depth,vocab)
    for block in net.blocks:
        if kind not in ('A','B01'):block.mix=Memory(d,kind)
        if kind!='B01':
            width=round((12*d*d-sum(p.numel() for p in block.mix.parameters()))/(3*d))
            block.up=nn.Linear(d,2*width,bias=False)
            block.down=nn.Linear(width,d,bias=False)
    return net
