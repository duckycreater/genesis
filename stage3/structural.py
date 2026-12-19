"""Fixed training streams, ordinary and structurally shifted development programs."""
import numpy as np
tasks=['recall','binding','graph','erase','branch','count','filter','nest']
def generate(k,r,n,shift):
    def rand(hi,m=None):return r.integers(hi,size=n if m is None else (n,m))
    idx=np.arange(n)
    q=np.full(n,98)
    if k<3:
        count=7 if k==0 else 4
        keys=r.random((n,count)).argsort(1)
        if k==0:
            ask=np.zeros(n,int) if shift else rand(6)+1
            ask=keys[idx,ask]
        else:
            ask=rand(4)
            extra=rand(4,3)
            if shift:
                extra=(extra%3+1+ask[:,None])%4
            else:
                # Ordinary queries always have at least one rewrite, at a random position.
                extra[idx,rand(3)]=ask
            keys=np.column_stack((keys,extra))
        values=rand(4,7)
        reg=np.zeros((n,7),int)
        for key,val in zip(keys.T,values.T):reg[idx,key]=val
        y=reg[idx,ask]
        if k==2:y=reg[idx,y]
        q=10+ask
        x=np.stack([keys+10,values+20],2).reshape(n,14)
    elif k==7:
        # Seven leaves, binary +/- modulo four and one unary negation.
        shape='dddddddoooooo' if shift else 'ddodododododo'
        stack=[];ops=[]
        for t in shape:
            if t=='d':
                a=rand(4);ops.append(a);stack.append(a)
            else:
                minus=rand(2);b,a=stack.pop(),stack.pop()
                ops.append(minus+4);stack.append((a+(1-2*minus)*b)%4)
        assert len(stack)==1
        y=(-stack.pop())%4
        x=np.stack(ops+[np.full(n,6)],1)+80
    else:
        m=[6,6,4,9][k-3]
        x=rand(m,14)
        if shift:
            j=rand(13)
            x[idx,j]=1;x[idx,j+1]=2
        else:
            while (bad:=((x[:,:-1]==1)&(x[:,1:]==2)).any(1)).any():
                x[bad]=r.integers(m,size=(bad.sum(),14))
        y=np.zeros(n)
        for a in x.T:
            if k==3:y=np.where(a<4,a,(y+2*a-7)%4)
            if k==4:y=np.where(a<4,(y+(a==y))%4,(y+a-3)%4)
            if k==5:y=np.minimum(y+(a==0),5)
            if k==6:y=.84*y+(a-4)
        if k==6:y=np.digitize(y,[-3,0,3])
        x=x+30+10*(k-3)
    return np.column_stack([np.full(n,k+1),x,q]).astype('int64'),(y[:,None]+110).astype('int64')

def build(seed,c):
    r=np.random.default_rng(740101);tr=np.random.default_rng(seed)
    dev={};chunks=[];seen=set()
    for k,name in enumerate(tasks):
        for shift in (False,True):
            x,y=generate(k,r,512,shift)
            ids=[]
            for i,row in enumerate(x):
                if row.tobytes() not in seen:
                    seen.add(row.tobytes());ids.append(i)
                if len(ids)==256:break
            assert len(ids)==256
            dev[name+('_shift' if shift else '_iid')]=x[ids],y[ids]
        todo=c['steps']*c['batch']//len(tasks)
        rows=[]
        while todo:
            x,y=generate(k,tr,todo,False)
            keep=[i for i,row in enumerate(x) if row.tobytes() not in seen]
            rows.append((x[keep],y[keep]))
            todo-=len(keep)
        chunks.append(tuple(np.concatenate(z).reshape(c['steps'],-1,z[0].shape[1]) for z in zip(*rows)))
    return tuple(np.concatenate(z,1) for z in zip(*chunks)),dev
