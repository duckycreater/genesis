import csv,json,sys,subprocess
from pathlib import Path
from train import Model, data, evaluate, digest, protocol, torch, np, manifest, cache, sha
from stress import oracle
from report import matmul

def saved(r):
    path=Path(r['raw']).with_suffix('.pt')
    assert digest(path)==r['checkpoint']
    ck=torch.load(path,map_location='cpu',weights_only=True)
    c=r['config']
    net=Model(r['kind'],c['d'],c['depth'],c['vocab'])
    net.load_state_dict(ck['model'])
    assert ck['meta']['step']==c['steps'] and ck['meta']['data']==r['data']
    assert all(int(s['step'])==c['steps'] for s in ck['opt']['state'].values())
    assert len(ck['opt']['state'])==len(list(net.parameters()))
    return net.eval()

def registry():
    return [json.loads(x) for x in Path('EXPERIMENT_REGISTRY.jsonl').read_text().splitlines()]

def check(root):
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32=False
    for r in manifest['records']:
        assert digest(cache/sha(r['url'].encode()))==r['source_sha']
        assert sha(np.load(cache/(r['split']+r['domain']+'.npy')).tobytes())==r['id_sha']
    for meter in Path('GPU_LEDGER.jsonl').read_text().splitlines():
        d=json.loads(meter)
        assert digest(Path(d['folder'])/'power.csv')==d['power_sha']
    groups={}
    with (root/'replay.csv').open('x',newline='') as f:
        w=csv.writer(f)
        w.writerow('task kind seed active steps inputs targets unique_train_windows dev_overlap dev_metrics max_nll_error max_accuracy_error proxy_flops mean_preclip_norm clip_rate'.split())
        for r in registry():
            p=Path(r['raw'])
            assert digest(p)==r['sha']
            raw=json.loads(p.read_text())
            if r['status']!='complete':
                assert not raw['steps'] and 'RuntimeError' in raw['trace']
                print('preserved failure',p)
                continue
            task,kind,seed,c=[r[k] for k in ['task','kind','seed','config']]
            assert c==protocol[task]==raw['config']
            assert json.loads(subprocess.check_output(['git','show',r['revision']+':protocol.json']))[task]==c
            assert r['manifest']==digest(Path('DATA_MANIFEST.json'))
            assert len(raw['steps'])==c['steps']
            assert [v['step'] for v in raw['curves']]==c['checkpoints']
            assert r['final']==raw['curves'][-1]
            key=(task,seed)
            if key not in groups:
                (X,Y),dev,fp=data(task,c,seed,'cpu')
                unique=set(map(bytes,X.numpy()))
                collision=sum(bytes(row) in unique for x,y in dev.values() for row in x.numpy())
                assert collision==0
                if task!='lm':
                    assert np.array_equal(oracle(X.numpy()),Y[:,-1].numpy())
                    for x,y in dev.values():
                        assert np.array_equal(oracle(x.numpy()),y[:,0].numpy())
                        assert len(set(np.unique(y.numpy(),return_counts=True)[1]))==1
                else:assert torch.equal(Y[:,:-1],X[:,1:])
                groups[key]=(X.numel(),Y.numel(),len(unique),collision,fp,{k:(x.cuda(),y.cuda()) for k,(x,y) in dev.items()})
            inputs,targets,unique_n,collision,fp,dev=groups[key]
            assert fp==r['data'] and inputs==r['final']['inputs'] and targets==r['final']['targets']
            net=saved(r).cuda()
            active=sum(p.numel() for p in net.parameters() if p.requires_grad)
            assert active==r['params']
            metrics=evaluate(net,dev,task!='lm',c['batch'])
            err=np.max([np.abs(np.subtract(v,r['final']['dev'][k])) for k,v in metrics.items()],0)
            flops=matmul(raw)
            assert flops==r['approx_train_product_flop']
            norms=np.array(raw['steps'])[:,2]
            w.writerow([task,kind,seed,active,c['steps'],inputs,targets,unique_n,collision,json.dumps(metrics),*err,flops,norms.mean(),(norms>1).mean()])
            f.flush()
            print(task,kind,seed,err)
            assert err[0]<1e-4 and err[1]==0

if __name__=='__main__':check(Path(sys.argv[1]))
