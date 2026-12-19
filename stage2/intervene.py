"""CPU diagnostics on frozen development checkpoints. Marginal interventions only."""
import csv,sys,json,time,hashlib
from pathlib import Path
from train import torch,np,protocol,lm_data,git,digest
from .replay import registry,saved
from .tasks import build,cfg
from .candidates import make

def load_model(path):
    r=json.loads(path.read_text())
    assert digest(path.with_suffix('.pt'))==r['checkpoint']
    net=make(r['kind'])
    net.load_state_dict(torch.load(path.with_suffix('.pt'),map_location='cpu',weights_only=True)['model'])
    return net.eval()

@torch.no_grad()
def context(folder):
    # Last prediction at positions 31,39,47,55,63 of the 40 official dev blocks.
    _,dev=lm_data(protocol['lm'],19)
    with (folder/'language.csv').open('x',newline='') as f:
        w=csv.writer(f)
        w.writerow('kind domain window end intervention loss current_id_rank next_correct repeat_age'.split())
        for r in registry():
            if r['task']!='lm':continue
            net=saved(r)
            for domain,(x,y) in dev.items():
                for t in [31,39,47,55,63]:
                    ids=torch.tensor(x[:,:t+1],dtype=torch.long)
                    gold=torch.tensor(y[:,t],dtype=torch.long)
                    old=ids[:,:-1].flip(1)==gold[:,None]
                    ages=torch.where(old.any(1),1+old.long().argmax(1),-1)
                    for name,a in [('full',ids),('self',ids[:,-1:]),('last8',ids[:,-8:]),('reversed_history',torch.cat([ids[:,:-1].flip(1),ids[:,-1:]],1))]:
                        z=net(a,last=True)[0][:,0]
                        nll=-z.log_softmax(-1).gather(1,gold[:,None])[:,0]
                        rank=(z>z.gather(1,ids[:,-1:])).sum(1)+1
                        for i in range(len(x)):
                            w.writerow([r['kind'],domain,i,t,name,nll[i].item(),int(rank[i]),int(z[i].argmax()==gold[i]),int(ages[i])])

@torch.no_grad()
def binding(folder):
    dev=build(103,4)[1]
    # New counterfactual cases. Last queried write and one unrelated write are changed separately.
    with (folder/'binding.csv').open('x',newline='') as f:
        w=csv.writer(f);w.writerow('kind seed split index age queried_writes correct change_both unrelated_both change_detected'.split())
        for p in sorted(Path('results/s2/mixed').glob('*-???.json')):
            net=load_model(p)
            for split in ['iid','ood']:
                a,b=dev['bind_'+split]
                x=torch.LongTensor(a)
                y=torch.LongTensor(b[:,0])
                key=(x[:,1:9]-49)//4==x[:,9:]-70
                def modify(mask):
                    z=x.clone()
                    j=8-mask.flip(1).long().argmax(1)
                    idx=torch.arange(len(x))
                    v=z[idx,j]-49
                    z[idx,j]=49+4*(v//4)+(v+1)%4
                    return z
                def predict(z):return net(z,last=True)[0][:,0].argmax(-1)
                orig=predict(x)
                other=predict(modify(~key))
                flip=predict(modify(key))
                age=key.flip(1).long().argmax(1)
                for i in range(len(x)):
                    ok=orig[i]==y[i]
                    w.writerow([net.blocks[0].mix.kind if hasattr(net.blocks[0].mix,'kind') else 'B01',int(p.stem.split('-')[1]),split,i,int(age[i]),int(key[i].sum()),int(ok),int(ok & (flip[i]==88+(y[i]-87)%4)),int(ok & (other[i]==y[i])),int(flip[i]!=orig[i])])

if __name__=='__main__':
    start=time.perf_counter()
    torch.set_num_threads(2)
    root=Path(sys.argv[1]);root.mkdir(parents=True)
    {'context':context,'binding':binding}[sys.argv[2]](root)
    (root/'meta.json').write_text(json.dumps(dict(seconds=time.perf_counter()-start,revision=git(),cloud_usd=0)))
