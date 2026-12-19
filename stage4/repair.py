"""Blind nearest-support repair. Score against the clean trace only after inference."""
from .transfer import load,torch,Path,generate,sys,np,time,json,git,pd
from stage3.structural import build

def calibrate(net,x):
    s=net(x)[1]
    return [torch.unique(z.flatten(0,1),dim=0) for z in s[3:]]

def repair(cache,books):
    out=list(cache[:3]);flags=[];edits=[]
    for x,c in zip(cache[3:],books):
        v=x.flatten(0,1)
        d,i=torch.cdist(v,c,compute_mode='donot_use_mm_for_euclid_dist').topk(2,largest=False)
        flag=d[:,0]>1e-4
        keep=flag&(d[:,0]<.6*d[:,1])
        out.append(torch.where(keep[:,None],c[i[:,0]],v).view_as(x))
        flags.append(flag.float().mean());edits.append(keep.float().mean())
    return out,float(torch.stack(flags).mean()),float(torch.stack(edits).mean())

@torch.no_grad()
def run(root):
    start=time.perf_counter();root.mkdir(parents=True);torch.set_num_threads(3)
    rows=[]
    for seed in [503,509,521]:
        net,r=load(root.parent/'mixed'/('Follow-'+str(seed)+'.json'))
        torch.manual_seed(seed)
        pair,_=build(seed,r['config'])
        t=time.perf_counter()
        books=calibrate(net,torch.LongTensor(pair[0][0]))
        setup=time.perf_counter()-t
        a,b=generate(1,np.random.default_rng(94732),384,False)
        for unseen in [False,True]:
            x=torch.LongTensor(a.copy());gold=torch.LongTensor(b[:,0])
            if unseen:
                x[:,1:-1:2]+=90;x[:,-1]+=90
            pre=x[:,:-1]
            cache=net(pre)[1]
            def answer(s):return net.step(x[:,-1],s)[0].argmax(1)
            ref=answer(cache)
            for damage in ['none','noise','large','swap','mix']:
                bad=list(cache[:3])
                for h in cache[3:]:
                    if damage in ['noise','large']:
                        v=h+torch.randn_like(h)*h.std()*(.25 if damage=='noise' else 1.5)
                    elif damage=='swap':v=h.roll(1,0)
                    elif damage=='mix':v=(h+h.roll(1,0))*.5
                    else:v=h
                    bad.append(v)
                tick=time.perf_counter()
                raw=answer(bad)
                cost=time.perf_counter()-tick
                tick=time.perf_counter()
                restored,flag,edited=repair(bad,books)
                fixed=answer(restored)
                repair_s=time.perf_counter()-tick
                tick=time.perf_counter()
                recomputed=net(x,last=True)[0][:,0].argmax(1)
                recompute=time.perf_counter()-tick
                assert torch.equal(recomputed,ref)
                rows.append(dict(seed=seed,unseen=unseen,damage=damage,flag=flag,edited=edited,
                        clean=float((ref==gold).float().mean()),raw=float((raw==gold).float().mean()),
                        fixed=float((fixed==gold).float().mean()),helped=int(((raw!=gold)&(fixed==gold)).sum()),
                        harmed=int(((raw==gold)&(fixed!=gold)).sum()),setup_s=setup,raw_s=cost,repair_s=repair_s,
                        rerun_s=recompute,book_bytes=sum(c.numel()*4 for c in books),symbols=len(books[0]),hidden=len(books[1])))
    pd.DataFrame(rows).to_csv(root/'repair.csv',index=False)
    (root/'meta.json').write_text(json.dumps(dict(seconds=time.perf_counter()-start,revision=git())))
if __name__=='__main__':run(Path(sys.argv[1]))
