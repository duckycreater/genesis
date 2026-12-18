"""P01 sequential reference, parallel scan, B01 and B02. See CONTRACT.md."""
import math
import torch
from torch import nn
from torch.nn import functional as F


def apply(a, x):
    return a*x if x.ndim==a.ndim else (a@x.unsqueeze(-1)).squeeze(-1)


def sequential(a,u,h):
    out=[]
    for at,ut in zip(a.unbind(1),u.unbind(1)):
        h=apply(at,h)+ut
        out.append(h)
    return torch.stack(out,1)


def scan(a,u,h):
    # Hillis-Steele, left aligned prefixes remain untouched.
    stride=1
    while stride<u.size(1):
        left,right=a[:,:-stride],a[:,stride:]
        combine=left*right if a.ndim==u.ndim else right@left
        u=torch.cat((u[:,:stride],apply(right,u[:,:-stride])+u[:,stride:]),1)
        a=torch.cat((a[:,:stride],combine),1)
        stride*=2
    return apply(a,h[:,None])+u


def reflection(v):
    n=v.norm(dim=-1,keepdim=True)
    w=v/torch.where(n>0,n,torch.ones_like(n))
    return torch.eye(v.size(-1),device=v.device,dtype=v.dtype)-2*w[...,None]*w[...,None,:]


class State(nn.Module):
    def __init__(self,d,kind):
        super().__init__()
        self.kind=kind
        self.b={'A':1,'S':1,'R':2,'N':4}[kind]
        m=d//self.b
        self.scale=nn.Linear(d,m)
        self.u=nn.Linear(d,d,bias=False)
        with torch.no_grad():
            rho=torch.exp(-1/torch.logspace(0,2,m))
            self.scale.bias.copy_(rho.atanh() if kind=='S' else rho.logit())
        if kind=='R':
            self.angle=nn.Linear(d,m)
            nn.init.zeros_(self.angle.bias)
        if kind=='N':self.vec=nn.Linear(d,2*d,bias=False)

    def factors(self,x,valid,reset):
        b=self.b
        s=self.scale(x)
        rho=s.tanh() if self.kind=='S' else s.sigmoid()
        u=self.u(x)*valid.unsqueeze(-1)
        rho=torch.where(valid[...,None],rho,1.).masked_fill(reset[...,None],0.)
        if b==1:return rho,u
        if b==2:
            a=math.pi*self.angle(x).tanh()
            c,z=a.cos(),a.sin()
            Q=torch.stack((c,-z,z,c),-1).unflatten(-1,(2,2))
        else:
            v,w=self.vec(x).chunk(2,-1)
            Q=reflection(w.unflatten(-1,(-1,b)))@reflection(v.unflatten(-1,(-1,b)))
        eye=torch.eye(b,device=x.device,dtype=x.dtype)
        Q=torch.where(valid[...,None,None,None],Q,eye)
        return rho[...,None,None]*Q,u.unflatten(-1,(-1,b))

    def forward(self,x,valid,reset,state,serial):
        a,u=self.factors(x,valid,reset)
        if state is None:state=torch.zeros_like(u[:,0])
        fn=sequential if serial else scan
        if self.b>1 and x.dtype==torch.float32:
            h=fn(a.double(),u.double(),state.double()).float()
        else:
            h=fn(a,u,state)
        return h.flatten(2),h[:,-1].clone()


class Attention(nn.Module):
    def __init__(self,d):
        super().__init__()
        self.qkv=nn.Linear(d,3*d,bias=False)
        self.width=d//4

    def rotate(self,x,pos):
        w=self.width
        freq=10000**(-torch.arange(0,w,2,device=x.device,dtype=x.dtype)/w)
        a=pos[:,None,:,None]*freq
        l,r=x.chunk(2,-1)
        return torch.cat((l*a.cos()-r*a.sin(),r*a.cos()+l*a.sin()),-1)

    def forward(self,x,valid,reset,state,fast):
        q,k,v=[y.unflatten(-1,(4,self.width)).transpose(1,2) for y in self.qkv(x).chunk(3,-1)]
        B,T=valid.shape
        counts=valid.long().cumsum(1)
        seg=reset.long().cumsum(1)
        if state is not None:counts=counts+state[3][:,None]
        pos=counts-1-torch.where(reset,counts-1,0).cummax(1).values
        q,k=self.rotate(q,pos),self.rotate(k,pos)
        mask=None
        keep=valid & (seg==seg[:,-1:])
        if not fast:
            mask=(seg[:,:,None]==seg[:,None,:]) & valid[:,None,:]
            mask=mask.tril()
            if state is not None:
                oldk,oldv,alive,_=state
                mask=torch.cat(((seg==0)[:,:,None]&alive[:,None,:],mask),2)
                keep=torch.cat((alive&(seg[:,-1:]==0),keep),1)
                k,v=torch.cat((oldk,k),2),torch.cat((oldv,v),2)
            mask=mask[:,None]
        h=F.scaled_dot_product_attention(q,k,v,attn_mask=mask,is_causal=fast)
        return h.transpose(1,2).flatten(2),(k,v,keep,pos[:,-1]+1)


class Block(nn.Module):
    def __init__(self,d,kind):
        super().__init__()
        self.norm=nn.RMSNorm(d,eps=1e-6)
        self.mix=Attention(d) if kind=='B01' else State(d,kind)
        self.out=nn.Linear(d,d,bias=False)
        self.norm2=nn.RMSNorm(d,eps=1e-6)
        self.up=nn.Linear(d,6*d,bias=False)
        self.down=nn.Linear(3*d,d,bias=False)

    def forward(self,x,valid,reset,state,fast,serial):
        h,state=self.mix(self.norm(x),valid,reset,state,fast if isinstance(self.mix,Attention) else serial)
        x=x+self.out(h)
        l,r=self.up(self.norm2(x)).chunk(2,-1)
        return x+self.down(F.silu(l)*r),state


class Model(nn.Module):
    def __init__(self,kind,d=64,depth=2,vocab=8192):
        super().__init__()
        assert d%8==0
        self.embed=nn.Embedding(vocab,d)
        nn.init.normal_(self.embed.weight,std=.02)
        self.blocks=nn.ModuleList(Block(d,kind) for _ in range(depth))
        self.norm=nn.RMSNorm(d,eps=1e-6)

    def forward(self,ids,valid=None,reset=None,state=None,serial=False,last=False):
        fast=state is None and valid is None and reset is None
        if valid is None:valid=torch.ones_like(ids,dtype=torch.bool)
        if reset is None:reset=torch.zeros_like(valid)
        elif (reset & ~valid).any():raise ValueError('reset on pad')
        if state is None:state=[None]*len(self.blocks)
        if len(state)!=len(self.blocks) or ids.size(1)==0:raise ValueError('bad state or empty')
        x=self.embed(ids)
        new=[]
        for layer,h in zip(self.blocks,state):
            x,m=layer(x,valid,reset,h,fast,serial)
            new.append(m)
        x=x[:,-1:] if last else x
        return F.linear(self.norm(x),self.embed.weight),new

    def step(self,ids,state=None,valid=None,reset=None):
        col=lambda x:None if x is None else x[:,None]
        z,new=self.forward(col(ids),col(valid),col(reset),state)
        return z[:,0],new

