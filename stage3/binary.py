"""Unknown-state neural control. Only binary observations on a finite input tree."""
from .discovery import system,words,simulate,choose,mismatch,evaluate
from train import torch,git,np,sys,time,json,Path
from torch import nn
from torch.nn import functional as F
import pandas as pd

class Predictor(nn.Module):
    def __init__(self):
        super().__init__()
        self.cell=nn.GRUCell(2,32)
        self.read=nn.Linear(32,1)

    def tree(self,d):
        h=torch.zeros(1,32)
        outputs=[h]
        for i in range(d):
            h=self.cell(torch.eye(2).repeat(len(h),1),h.repeat_interleave(2,0))
            outputs.append(h)
        return self.read(torch.cat(outputs)).flatten()

    def stream(self,x):
        h=torch.zeros(len(x),32);pred=[]
        for a in x.T:
            h=self.cell(torch.eye(2)[a],h)
            pred.append(self.read(h).flatten()>0)
        return torch.stack(pred,1).numpy()

def run(root,pilot):
    root.mkdir(parents=True)
    torch.set_num_threads(1)
    start=time.perf_counter();records=[];curves=[]
    d=9
    for seed in ([397] if pilot else [401,409,419]):
        for kind,n in ([('cycle',6)] if pilot else [('cycle',6),('cycle',16),('erase',16),('delayed',16)]):
            target=system(kind,n,seed)
            data={p:simulate(target,p) for p in words(d)}
            labels=torch.FloatTensor(list(data.values()))
            x=np.random.default_rng(7109).integers(2,size=(512,128))
            z=np.zeros(len(x),int);obs=[]
            for a in x.T:z=target[0][z,a];obs.append(target[1][z])
            y=np.stack(obs,1)
            key=dict(kind=kind,n=n,seed=seed)
            startfit=time.perf_counter()
            torch.manual_seed(seed)
            model=Predictor()
            opt=torch.optim.Adam(model.parameters(),lr=.01)
            # Each depth carries equal total loss weight.
            weight=torch.tensor([2.**-len(p) for p in data])
            maxstep=80 if pilot else 400
            for i in range(maxstep+1):
                z=model.tree(d)
                loss=(F.binary_cross_entropy_with_logits(z,labels,reduction='none')*weight).sum()/(d+1)
                if i in [0,40,80,100,200,400]:
                    curves.append(dict(**key,step=i,nll=loss.item(),errors=int(((z>0)!=labels).sum()),elapsed=time.perf_counter()-startfit))
                if i==maxstep:break
                opt.zero_grad(set_to_none=True);loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
                opt.step()
            fit=time.perf_counter()-startfit
            with torch.no_grad():
                t=time.perf_counter()
                recovered=dict(zip(data,(model.tree(d)>0).long().tolist()))
                _,size,k,missing,conf,m=choose(recovered,d)
                extract=time.perf_counter()-t
                tick=time.perf_counter()
                a=model.stream(torch.LongTensor(x))
                native=time.perf_counter()-tick
                tick=time.perf_counter()
                acc,end,path,_=evaluate(m,x,y)
                discrete=time.perf_counter()-tick
                # Serialize a small transparent tensor archive.
                np.savez(root/(kind+str(n)+'-'+str(seed)+'.npz'),**{k:v.numpy() for k,v in model.state_dict().items()})
                records.append(dict(**key,steps=maxstep,params=sum(p.numel() for p in model.parameters()),fit_s=fit,
                    train_wrong=sum(recovered[p]!=v for p,v in data.items()),native_s=native,extract_s=extract,lookup_s=discrete,
                    states=size,k=k,native_accuracy=(a==y).mean(),native_path=(a==y).all(1).mean(),
                    extracted_accuracy=acc,extracted_path=path,exact=mismatch(target,m) is None))
            print(kind,n,seed,records[-1]['train_wrong'],round(fit,2),flush=True)
            pd.DataFrame(records).to_csv(root/'binary.csv',index=False)
            pd.DataFrame(curves).to_csv(root/'curves.csv',index=False)
    (root/'meta.json').write_text(json.dumps(dict(seconds=time.perf_counter()-start,revision=git())))
if __name__=='__main__':run(Path(sys.argv[1]),'pilot' in sys.argv)
