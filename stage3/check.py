"""Null controls and consistency checks for fixed Stage 3 artifacts."""
from .odd import fit,direct,oracle,threadpool_limits
from .probes import loaded,torch,np,Path,sys,json,pd,time,git,digest,build,cfg
from train import Model,state_data
from .structural import tasks

@torch.no_grad()
def check(root):
    root.mkdir(parents=True)
    torch.set_num_threads(2)
    base=root.parent
    tick=time.perf_counter()
    null=[];chance=[]
    for line in Path('EXPERIMENT_REGISTRY.jsonl').read_text().splitlines():
        r=json.loads(line)
        if r['kind']!='N' or r['task'] not in ['short','terminal']:continue
        p=Path(r['raw']).with_suffix('.pt')
        rows=np.unique(state_data(r['config'],r['seed'])[0][0],axis=0)-1
        y=oracle(rows)[:,-1]
        for trained in ([False,True] if r['task']=='short' else [True]):
            torch.manual_seed(r['seed'])
            net=Model('N',64,2,16)
            if trained:
                assert digest(p)==r['checkpoint']
                net.load_state_dict(torch.load(p,map_location='cpu',weights_only=True)['model'])
            f=direct(net)
            h=torch.zeros(len(rows),64)
            for a in rows.T:h=f(h,torch.LongTensor(a))
            idx=np.random.default_rng(174).permutation(len(rows))
            q,one,odd,even=fit(f,h[idx],rows[idx,-1])
            if trained:
                with np.load(base/'odd'/(r['id']+'.npz')) as orig:
                    for j,m in [('membership',q),('idx',idx),('odd',odd),('even',even)]:assert np.array_equal(orig[j],m)
            from sklearn.metrics import adjusted_rand_score
            null.append(dict(model=r['id'],trained=trained,k=len(even),centers=len(one)-1,ari=adjusted_rand_score(y[idx],q)))
    for seed in cfg['seeds']:
        pair,dev=build(seed,cfg['struct'])
        for i,k in enumerate(tasks):
            answers=pair[1][:,i*16:(i+1)*16].ravel()
            for split in ('iid','shift'):
                name=k+'_'+split
                x,y=dev[name]
                chance.append(dict(seed=seed,task=name,training_majority=np.mean(y==np.bincount(answers).argmax()),
                     uniform=1/(6 if k=='count' else 4),task_dev_majority=np.bincount(y.ravel()).max()/len(y)))
    for rec in pd.read_csv(base/'summary2/runs.csv').itertuples():
        p=Path(rec.path)
        assert digest(p)==rec.sha and digest(p.with_suffix('.pt'))==rec.checkpoint
    for rec in pd.read_csv(base/'summary2/meters.csv').itertuples():
        assert digest(base/rec.folder/'power.csv')==rec.power_sha
    eff=pd.read_csv(base/'probes/effects.csv').query("method=='original'")
    cv=pd.read_csv(base/'summary2/curves.csv').query("group!='pilot'")
    end=cv[cv.step.isin([120,320])]
    v=eff.merge(end,on=['task','kind','seed'],validate='one_to_one')
    assert len(v)==270
    print('Max CPU vs GPU log loss error',abs(v.nll_x-v.nll_y).max(),'Max accuracy gap',abs(v.accuracy-v.acc/100).max())
    assert np.allclose(v.nll_x,v.nll_y,atol=1e-4) and np.allclose(v.accuracy,v.acc/100)
    pd.DataFrame(null).to_csv(root/'null.csv',index=False)
    pd.DataFrame(chance).to_csv(root/'chance.csv',index=False)
    (root/'meta.json').write_text(json.dumps(dict(seconds=time.perf_counter()-tick,revision=git(),
         max_nll_error=abs(v.nll_x-v.nll_y).max(),max_acc_error=abs(v.accuracy-v.acc/100).max())))
if __name__=='__main__':
    with threadpool_limits(limits=2):check(Path(sys.argv[1]))
