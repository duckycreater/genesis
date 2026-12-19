"""Small alternative transition families. Shared representation, trainer and decoder."""
from torch import nn
import torch
from models import State,Model,reflection

class Transition(State):
    def __init__(self,d,kind):
        nn.Module.__init__(self)
        self.kind,self.b=kind,4
        if kind=='Center':
            self.vec=nn.Linear(d,2*d,bias=False)
            self.center=nn.Parameter(torch.randn(d//4,4)*.5)
        elif kind=='Map':
            self.matrix=nn.Linear(d,4*d,bias=False)
        else:raise ValueError(kind)

    def factors(self,x,valid,reset):
        eye=torch.eye(4,device=x.device,dtype=x.dtype)
        if self.kind=='Center':
            v,w=self.vec(x).chunk(2,-1)
            a=reflection(w.unflatten(-1,(-1,4)))@reflection(v.unflatten(-1,(-1,4)))
            base=self.center
        else:
            logits=self.matrix(x).unflatten(-1,(-1,4,4))
            a=(2*logits+eye).softmax(-2)
            base=eye[0]
        # h is measured relative to center (Center) or initial point (Map).
        delta=(a@base.unsqueeze(-1)).squeeze(-1)-base
        u=-delta if self.kind=='Center' else delta
        a=torch.where(valid[...,None,None,None],a,eye)
        return a.masked_fill(reset[...,None,None,None],0.),u*valid[...,None,None]

class Attenuated(State):
    def factors(self,x,valid,reset):
        a,u=super().factors(x,valid,reset)
        return torch.where(valid[...,None,None,None],a*.25,a),u

def make(kind,d=48,depth=2,vocab=96,match=True):
    if kind in ('Ncap','Nloose'):
        assert not match
        model=make('N',d,depth,vocab,False)
        if kind=='Ncap':
            for block in model.blocks:
                mixer=Attenuated(d,'N')
                mixer.load_state_dict(block.mix.state_dict())
                block.mix=mixer
        return model
    custom=kind in ('Center','Map')
    model=Model('A' if custom else kind,d,depth,vocab)
    for block in model.blocks:
        if custom:block.mix=Transition(d,kind)
        if match:
            # Compensate for different projections using the existing SwiGLU.
            mix=sum(p.numel() for p in block.mix.parameters())
            m=round((12*d*d-mix)/(3*d))
            block.up=nn.Linear(d,2*m,bias=False)
            block.down=nn.Linear(m,d,bias=False)
    return model
