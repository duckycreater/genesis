"""Frozen linear readouts of frequent token identity, read only train and dev."""
import sys,json,csv,time
from pathlib import Path
from train import torch,np,git,digest,protocol,lm_data
from .candidates import make

@torch.no_grad()
def hidden(net,x):
    vals=[]
    for ids in torch.LongTensor(x).split(32):
        z=net.embed(ids)
        for layer in net.blocks:z,_=layer(z,ids>=0,ids<0,None,True,False)
        vals.append(net.norm(z).double())
    return torch.cat(vals)

def run(root):
    start=time.perf_counter()
    torch.set_num_threads(3)
    root.mkdir(parents=True)
    with (root/'readout.csv').open('x',newline='') as f:
        w=csv.writer(f)
        w.writerow('kind seed domain lag examples accuracy majority_accuracy participation_ratio'.split())
        for path in sorted(Path('results/s2/language').glob('*-???.json')):
            r=json.loads(path.read_text())
            ck=path.with_suffix('.pt')
            assert digest(ck)==r['checkpoint']
            net=make(r['kind'],64,2,8192,False)
            net.load_state_dict(torch.load(ck,map_location='cpu',weights_only=True)['model'])
            (x,_),dev=lm_data(protocol['lm'],r['seed'])
            # 320 random crops from the original LM training schedule.
            x=x[:320]
            classes=np.bincount(x.flatten()).argsort()[-32:][::-1]
            index=torch.full((8192,),-1)
            index[torch.tensor(classes.copy())]=torch.arange(32)
            h=hidden(net,x)
            features={k:hidden(net,a) for k,(a,b) in dev.items()}
            for lag in [0,1,8,32]:
                def subset(z,ids):
                    labels=index[torch.LongTensor(ids[:,:64-lag])]
                    mask=labels>=0
                    return z[:,lag:][mask],labels[mask]
                a,b=subset(h,x)
                mu=a.mean(0)
                a=a-mu
                y=torch.nn.functional.one_hot(b,32).double()
                bias=y.mean(0)
                weight=torch.linalg.solve(a.T@a+torch.eye(64)*1.,a.T@(y-bias))
                for k,v in features.items():
                    z,t=subset(v,dev[k][0])
                    pred=((z-mu)@weight+bias).argmax(1)
                    sv=torch.linalg.eigvalsh(torch.cov(z.T))
                    w.writerow([r['kind'],r['seed'],k,lag,len(t),float((pred==t).double().mean()),float((bias.argmax()==t).double().mean()),float(sv.sum()**2/(sv@sv))])
            print(path.stem,time.perf_counter()-start,flush=True)
    (root/'meta.json').write_text(json.dumps(dict(seconds=time.perf_counter()-start,revision=git(),cloud_usd=0)))

if __name__=='__main__':run(Path(sys.argv[1]))
