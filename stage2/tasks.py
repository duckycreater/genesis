"""Uniform random programs. Task tags 1..8, answer ids 88..93, fixed length 10."""
from pathlib import Path
import json
import numpy as np
from train import table,sha

cfg=json.loads(Path(__file__).with_name('panel.json').read_text())
families=cfg['tasks']
# Task, eight instructions, query. Disjoint alphabets for state operations.
counts=[6,5,6,6,5,0,4,0]
offsets=[10,16,21,27,33,38,45,49]

def generate(k,n,rng,split):
    hold=split=='ood'
    query=np.full(n,85)
    if k==7:
        # Four initial bindings and four later writes. Hold out a query alias
        # where the queried variable is updated at both first and last rewrite.
        keys=np.argsort(rng.random((n,4)),axis=1)
        q=rng.integers(4,size=n)
        rest=rng.integers(4,size=(n,4))
        if hold:rest[:,0]=rest[:,-1]=q
        else:
            bad=(rest[:,0]==q)&(rest[:,-1]==q)
            rest[bad,-1]=(q[bad]+1)%4
        a=np.concatenate((keys,rest),1)
        val=rng.integers(4,size=a.shape)
        op=4*a+val
        query=70+q
        last=7-(a[:,::-1]==q[:,None]).argmax(1)
        y=val[np.arange(n),last]
    elif k==5:
        # Postfix expressions with four operands, binary +/- mod 5, then negation.
        shape='ddddooo' if hold else 'ddoddoo'
        stack=[]; program=[]
        for ch in shape:
            if ch=='d':
                v=rng.integers(5,size=n);stack.append(v);program.append(v)
            else:
                sign=rng.integers(2,size=n);b,a=stack.pop(),stack.pop()
                stack.append((a+(1-2*sign)*b)%5);program.append(5+sign)
        assert len(stack)==1
        op=np.stack(program+[np.full(n,7)],1)
        y=(-stack[0])%5
    else:
        def sample(size):return rng.integers(counts[k],size=(size,8))
        op=sample(n)
        def banned(o):return ((o[:,:-1]==1)&(o[:,1:]==2)).any(1)
        if hold:
            j=rng.integers(7,size=n)
            op[np.arange(n),j]=1;op[np.arange(n),j+1]=2
        else:
            while (bad:=banned(op)).any():op[bad]=sample(bad.sum())
        y=np.zeros(n,dtype=np.int64)
        for t in op.T:
            if k==0:y=table[y,t]
            elif k==1:y=(y+t)%5
            elif k==2:y=np.where(t<4,t,(y+2*t-7)%4)
            elif k==3:y=np.where(t<4,np.where(y==t,(y+1)%4,y),(y+t-3)%4)
            elif k==4:
                # a,b,c,d ; replace a by b, b by c, c by d, d by a, or reverse
                y=np.where(t==4,3-y,np.where(y==t,(t+1)%4,y))
            elif k==6:y=y+(t==0)
        if k==6:y=np.minimum(y,5)
    x=np.column_stack([np.full(n,k+1),op+offsets[k],query])
    return x.astype('int64'),(y[:,None]+88).astype('int64')

def build(seed,steps=None):
    r=np.random.default_rng(cfg['dev_seed'])
    tr=np.random.default_rng(seed)
    steps=steps or cfg['steps']
    dev={}; batches=[];seen=set()
    for k,name in enumerate(families):
        for split in ['iid','ood']:
            n=cfg['dev_per_cell']
            x,y=generate(k,4*n,r,split)
            idx=[]
            for i,row in enumerate(x):
                if row.tobytes() not in seen:
                    seen.add(row.tobytes());idx.append(i)
                    if len(idx)==n:break
            assert len(idx)==n
            dev[name+'_'+split]=x[idx],y[idx]
        n=steps*cfg['batch']//len(families)
        pieces=[]
        while n:
            x,y=generate(k,n,tr,'train')
            ix=[i for i,v in enumerate(x) if v.tobytes() not in seen]
            pieces.append((x[ix],y[ix]));n-=len(ix)
        batches.append(tuple(np.concatenate(z).reshape(steps,-1,z[0].shape[1]) for z in zip(*pieces)))
    pair=tuple(np.concatenate(z,1) for z in zip(*batches))
    fp=sha(b''.join(q.tobytes() for xy in [pair,*dev.values()] for q in xy))
    return pair,dev,fp

