"""Post-selection development diagnostic for all short models. CPU serial path."""
import torch, itertools, numpy as np, time, json, subprocess, hashlib, csv
from pathlib import Path
from models import Model
from train import state_data,labels

def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()

def oracle(x):
    perms=np.array(list(itertools.permutations([0,1,2])))
    current=np.tile(np.arange(3),(len(x),1))
    for op in x.T:
        current=np.take_along_axis(perms[op-1],current,axis=1)
    return (perms[None]==current[:,None]).all(-1).argmax(-1)+8

def pairs(n):
    rng=np.random.default_rng(49000+n)
    x=rng.integers(1,7,(384,n))
    y=oracle(x)
    flip=x.copy()
    flip[:,0]=flip[:,0]%6+1
    other=oracle(flip)
    assert (other!=y).all()
    # Inserting an operation and its inverse must leave the final state unchanged.
    a=rng.integers(1,7,(len(x),1))
    perms=list(itertools.permutations(range(3)))
    inv=np.array([perms.index(tuple(np.argsort(p)))+1 for p in perms])[a-1]
    z=np.concatenate([x[:,:2],a,inv,x[:,2:]],1)
    assert np.array_equal(oracle(z),y)
    return x,flip,z,y,other

@torch.no_grad()
def run(root):
    clock=time.perf_counter
    t=clock()
    torch.set_num_threads(3)
    root.mkdir(parents=True)
    path=root/'stress.csv'
    sets={n:pairs(n) for n in [8,16,32,128,256]}
    with path.open('w',newline='') as f:
        w=csv.writer(f)
        w.writerow('model seed length item truth changed_truth original changed insertion'.split())
        for p in sorted(Path('results/short').glob('*.json')):
            r=json.loads(p.read_text()); ck=p.with_suffix('.pt')
            assert digest(ck)==r['checkpoint']
            saved=torch.load(ck,map_location='cpu',weights_only=True)
            net=Model(r['kind'],64,2,16)
            net.load_state_dict(saved['model']);net.eval()
            def predict(x):
                return torch.cat([net(a,serial=True,last=True)[0][:,0].argmax(-1) for a in torch.tensor(x,dtype=torch.long).split(48)]).numpy()
            train,dev=state_data(r['config'],r['seed'])
            assert not set(map(tuple,train[0]))&set(map(tuple,dev['4'][0]))
            for k,(x,y) in dev.items():
                assert np.array_equal(oracle(x),y[:,0])
                acc=(predict(x)==y[:,0]).mean()
                assert abs(acc-r['curves'][-1]['dev'][k][1])<1e-6
            for n,(x,flip,z,y,other) in sets.items():
                for i,row in enumerate(zip(y,other,predict(x),predict(flip),predict(z))):
                    w.writerow([r['kind'],r['seed'],n,i,*row])
            print(p.stem,clock()-t,flush=True)
    (root/'meta.json').write_text(json.dumps(dict(seconds=clock()-t,revision=subprocess.check_output(['git','rev-parse','HEAD']).decode().strip(),data_sha=hashlib.sha256(b''.join(a.tobytes() for tup in sets.values() for a in tup)).hexdigest(),sha=digest(path))))

if __name__=='__main__':
    import sys
    run(Path(sys.argv[1]))
