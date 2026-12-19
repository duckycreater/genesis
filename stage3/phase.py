"""Unknown class count and clock phase probes on frozen training states."""
from .audit import *
from sklearn.metrics import silhouette_score

@torch.no_grad()
def main(root):
    start=time.perf_counter()
    root.mkdir(parents=True)
    torch.set_num_threads(3)
    sizes=[];phase=[];models=[]
    for line in Path('EXPERIMENT_REGISTRY.jsonl').read_text().splitlines():
        r=json.loads(line)
        if r['kind']!='N' or r['task'] not in ['short','terminal']:continue
        p=Path(r['raw']).with_suffix('.pt')
        assert digest(p)==r['checkpoint']
        net=Model('N',64,2,16).eval()
        net.load_state_dict(torch.load(p,map_location='cpu',weights_only=True)['model'])
        f=direct(net)
        rows=torch.LongTensor(np.unique(state_data(r['config'],r['seed'])[0][0],axis=0))
        logits,s=net(rows)
        pred=np.unique(logits[:,-1].argmax(1).numpy(),return_inverse=True)[1]
        last=rows[:,-1].numpy()
        h=s[0].flatten(1)
        def means(q):return torch.stack([h[q==j].mean(0) for j in np.unique(q)])
        truth=oracle(np.array(list(itertools.product(range(6),repeat=2))))[:,-1].reshape(6,6)
        for method,z in [('raw',h),('remove_last',h-means(last)[last-1]+h.mean(0))]:
            a=z.numpy()
            for k in range(2,13):
                q=KMeans(n_clusters=k,n_init=8,random_state=79).fit_predict(a)
                val=silhouette_score(a,q)
                c=means(q)
                names=np.array([np.bincount(pred[q==j]).argmax() for j in range(k)])
                table=assign(f(c.repeat_interleave(6,0),torch.arange(6).repeat(k)),c).reshape(k,6)
                exact=len(set(names))==6 and np.array_equal(names[table.numpy()],truth[names])
                sizes.append(dict(model=r['id'],method=method,k=k,silhouette=val,ari=ari(pred,q),exact=exact))
        c=means(pred)
        # All distinct state and word combinations. Round only after the final operation.
        h0=c
        target=np.arange(len(c))
        for span in range(1,7):
            h0=f(h0.repeat_interleave(6,0),torch.arange(6).repeat(len(h0)))
            target=truth[target].ravel()
            guessed=assign(h0,c).numpy()
            phase.append(dict(model=r['id'],span=span,cases=len(target),acc=(guessed==target).mean()))
        # Estimate action from predicted length-four endpoints after exactly two writes.
        m=assign(f(f(c.repeat_interleave(36,0),torch.arange(6).repeat_interleave(6).repeat(6)),torch.arange(6).repeat(36)),c).view(6,6,6)
        pair=torch.tensor(list(itertools.product(range(6),repeat=2)))
        init=assign(f(f(torch.zeros(36,64),pair[:,0]),pair[:,1]),c).reshape(6,6)
        models.append(dict(model=r['id'],pairs=int((m.numpy()==truth[truth]).sum()),initial=int((init.numpy()==truth).sum())))
        print(r['id'],models[-1],flush=True)
    for name,rec in [('selection',sizes),('phase',phase),('pairs',models)]:pd.DataFrame(rec).to_csv(root/(name+'.csv'),index=False)
    (root/'meta.json').write_text(json.dumps(dict(seconds=time.perf_counter()-start,revision=git())))
if __name__=='__main__':
    with threadpool_limits(limits=2):main(Path(sys.argv[1]))
