"""Can predictions outside the observed tree supply missing tests?"""
from .binary import Predictor,torch,np,pd,Path,sys,json,git,time,words,simulate,system,choose,mismatch
from .discovery import evaluate

@torch.no_grad()
def run(root):
    start=time.perf_counter()
    root.mkdir(parents=True)
    torch.set_num_threads(2)
    out=[]
    for row in pd.read_csv(root.parent/'binary'/'binary.csv').itertuples():
        model=Predictor()
        name=row.kind+str(row.n)+'-'+str(row.seed)
        with np.load(root.parent/'binary'/(name+'.npz')) as ck:
            model.load_state_dict({k:torch.tensor(v) for k,v in ck.items()})
        target=system(row.kind,row.n,row.seed)
        x=np.random.default_rng(7109).integers(2,size=(512,128))
        z=np.zeros(len(x),int);obs=[]
        for a in x.T:z=target[0][z,a];obs.append(target[1][z])
        y=np.stack(obs,1)
        for depth in (9,10,11,12):
            t=time.perf_counter()
            tree=words(depth)
            outputs=model.tree(depth)
            pred=dict(zip(tree,(outputs>0).long().tolist()))
            tick=time.perf_counter()
            wrong,size,k,_,_,m=choose(pred,depth)
            dur=time.perf_counter()-tick
            actual={p:simulate(target,p) for p in tree}
            base=choose(actual,depth)[-1]
            if depth==9:assert actual==pred and size==row.states
            a,_,path,_=evaluate(m,x,y)
            out.append(dict(model=name,kind=row.kind,n=row.n,seed=row.seed,d=depth,states=size,k=k,
               forward_s=tick-t,fit_s=dur,observed_disagreements=sum(pred[p]!=actual[p] for p in actual),
               exact=mismatch(target,m) is None,with_real_data=mismatch(target,base) is None,acc=a,whole=path))
    pd.DataFrame(out).to_csv(root/'extra.csv',index=False)
    (root/'meta.json').write_text(json.dumps(dict(seconds=time.perf_counter()-start,revision=git())))
if __name__=='__main__':run(Path(sys.argv[1]))
