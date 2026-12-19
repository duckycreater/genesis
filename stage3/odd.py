"""Cluster without predicted or gold labels. Audit induced intermediate classes afterward."""
from .audit import *
from sklearn.metrics import silhouette_score

def fit(f,h,last):
    tokens=np.unique(last)
    mu=torch.stack([h[last==j].mean(0) for j in tokens])
    residual=(h-mu[last]+h.mean(0)).numpy()
    sets=[]
    for k in range(2,13):
        q=KMeans(n_clusters=k,n_init=8,random_state=79).fit_predict(residual)
        sets.append((silhouette_score(residual,q),k,q))
    _,k,q=max(sets,key=lambda item:item[0])
    centers=torch.stack([h[q==j].mean(0) for j in range(k)])
    ops=torch.LongTensor(tokens)
    def advance(v):return f(v.repeat_interleave(len(ops),0),ops.repeat(len(v)))
    first=advance(torch.cat([centers,torch.zeros(1,h.shape[1])]))
    one=assign(first,centers).view(k+1,-1).numpy()
    next_test=assign(advance(first),centers).view(len(first),-1).numpy()
    edges,ids=np.unique(next_test,axis=0,return_inverse=True)
    return q,one,ids.reshape(k+1,-1),edges

@torch.no_grad()
def run(root):
    root.mkdir(parents=True)
    start=time.perf_counter();out=[]
    torch.set_num_threads(3)
    for line in Path('EXPERIMENT_REGISTRY.jsonl').read_text().splitlines():
        r=json.loads(line)
        if r['kind']!='N' or r['task'] not in ['short','terminal']:continue
        net=Model('N',64,2,16).eval()
        p=Path(r['raw']).with_suffix('.pt')
        assert digest(p)==r['checkpoint']
        net.load_state_dict(torch.load(p,map_location='cpu',weights_only=True)['model'])
        rows=np.unique(state_data(r['config'],r['seed'])[0][0],axis=0)-1
        f=direct(net)
        h=torch.zeros(len(rows),64)
        for op in rows.T:h=f(h,torch.LongTensor(op))
        for n in [96,384,len(rows)]:
            idx=np.random.default_rng(174).permutation(len(rows))[:n]
            t=time.perf_counter()
            q,one,odd,even=fit(f,h[idx],rows[idx,-1])
            fit_s=time.perf_counter()-t
            # State names, operation meaning and truth tables are used only for post-fit scoring.
            truth=oracle(rows[idx])[:,-1]
            names=np.array([np.bincount(truth[q==i]).argmax() for i in range(len(odd)-1)])
            table=oracle(np.array(list(itertools.product(range(6),repeat=2))))[:,-1].reshape(6,6)
            want=np.vstack([table[names],table[0]])
            seq=np.random.default_rng(1871).integers(6,size=(512,1024))
            t=time.perf_counter();s=np.full(len(seq),len(names))
            path=[]
            for j,a in enumerate(seq.T):
                s=(even if j%2 else odd)[s,a]
                path.append(s)
            path=np.stack(path,1)
            cost=time.perf_counter()-t
            gt=oracle(seq)
            full=names[path[:,1::2]]==gt[:,1::2]
            out.append(dict(model=r['id'],n=n,k=len(names),odd=len(even),train_ari=ari(truth,q),
                 single_cells=(names[one]==want).sum(),odd_ari=ari(want.ravel(),odd.ravel()),
                 pairs=(names[even[odd]]==table[want]).sum(),pair_cases=want.size*6,
                 all_even=full.all(1).mean(),odd_path_ari=ari(path[:,::2].ravel(),gt[:,::2].ravel()),
                 fit_s=fit_s,lookup_s=cost))
            if n==len(rows):np.savez(root/(r['id']+'.npz'),membership=q,idx=idx,single=one,odd=odd,even=even)
        print(out[-1],flush=True)
        pd.DataFrame(out).to_csv(root/'odd.csv',index=False)
    (root/'meta.json').write_text(json.dumps(dict(seconds=time.perf_counter()-start,revision=git())))
if __name__=='__main__':
    with threadpool_limits(limits=2):run(Path(sys.argv[1]))
