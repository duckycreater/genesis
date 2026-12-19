"""Distribution shift, address collisions, continuous and hidden stochastic processes."""
from .probes import loaded,torch,np,time,sys,json,git,Path,pd,build
from .structural import generate
from .discovery import system,simulate,choose,words,mismatch

def posterior(obs,jump,noise,threshold):
    p=np.full(len(obs),.5)
    result=[];changed=0
    for a in obs.T:
        p=p*(1-jump)+(1-p)*jump
        like=np.where(a==1,1-noise,noise)
        p=p*like/(p*like+(1-p)*(1-like))
        use=np.maximum(p,1-p)>=threshold
        changed+=use.sum()
        p=np.where(use,(p>=.5).astype(float),p)
        result.append(p)
    return np.array(result).T,changed/obs.size

def uncertainty(r,seed):
    states=[]
    def sample(n):
        b=r.integers(2,size=(n,1))
        latent=(b+(r.random((n,128))<.08).cumsum(1))%2
        return latent,(latent+(r.random(latent.shape)<.24))%2
    _,obs=sample(512)
    truth,x=sample(1024)
    tick=time.perf_counter()
    # Symmetric binary HMM. Autocorrelation at lag k is (1-2*noise)^2*(1-2*jump)^k.
    a=2*obs-1
    s,t=[(a[:,:-i]*a[:,i:]).mean() for i in (1,2)]
    jump=(1-t/s)/2;noise=(1-s/np.sqrt(t))/2
    fit=time.perf_counter()-tick
    for label,threshold in [('soft',2),('select',.9),('hard',.5),('oracle',2)]:
        tick=time.perf_counter()
        p,rate=posterior(x,*( (.08,.24) if label=='oracle' else (jump,noise)),threshold)
        dur=time.perf_counter()-tick
        states.append(dict(seed=seed,task='hmm',method=label,fit_s=fit,infer_s=dur,rate=rate,err=((p-truth)**2).mean(),
                           acc=((p>=.5)==truth).mean(),jump=jump,noise=noise))
    drive=r.normal(size=(1536,128))
    z=np.zeros(len(drive));y=[]
    for u in drive.T:
        z=.975*z+.2*u
        y.append(z)
    y=np.array(y).T
    tick=time.perf_counter()
    design=np.stack([y[:512,:-1],drive[:512,1:]],2).reshape(-1,2)
    alpha,beta=np.linalg.lstsq(design,y[:512,1:].ravel(),rcond=None)[0]
    fit=time.perf_counter()-tick
    for levels in [0,8,32,128]:
        tick=time.perf_counter()
        z=np.zeros(1024);pred=[]
        for u in drive[512:].T:
            z=alpha*z+beta*u
            if levels:
                z=np.round(np.clip((z+4)/8,0,1)*(levels-1))*8/(levels-1)-4
            pred.append(z)
        dur=time.perf_counter()-tick
        states.append(dict(seed=seed,task='analog',method='levels'+str(levels),fit_s=fit,infer_s=dur,
                           err=((np.array(pred).T-y[512:])**2).mean()))
    return states

@torch.no_grad()
def run(root):
    root.mkdir(parents=True)
    torch.set_num_threads(3)
    tick=time.perf_counter()
    rel=[];cases=[];hidden=[]
    for seed in [401,409,419]:
        rng=np.random.default_rng(seed+450)
        cases+=uncertainty(rng,seed)
        # Oracle generator used only to construct an observed binary training tree and score results.
        for family,n in [('cycle',16),('cycle',32),('erase',16)]:
            target=system(family,n,seed)
            clean={p:simulate(target,p) for p in words(12)}
            for eps in [0,.01,.05]:
                noisy={p:y^int(rng.random()<eps) for p,y in clean.items()}
                t=time.perf_counter()
                wrong,size,k,missing,conf,h=choose(noisy,12)
                hidden.append(dict(seed=seed,kind=family,n=n,noise=eps,fit_s=time.perf_counter()-t,k=k,states=size,
                        missing=missing,conflicts=conf,train_wrong=wrong,exact=mismatch(target,h) is None))
    for seed in [401,409,419]:
        for name in ['B01','A','Delay','Soft','Hard']:
            net,r=loaded(root.parent/'mixed'/(name+'-'+str(seed)+'.json'))
            for k in [0,1]:
                rng=np.random.default_rng(340194+k)
                for shift in [False,True]:
                    x,y=generate(k,rng,1024,shift)
                    for method in ['original','recode','swap_tag','late','mode']:
                        a=x.copy()
                        if method=='swap_tag':a[:,0]=2-k
                        if method=='recode':
                            a[:,1:-1:2]+=61;a[:,-1]+=61
                        pos=a[:,1:-1:2]==a[:,-1:]
                        val=a[:,2:-1:2]-20
                        if method=='late':
                            pred=val[np.arange(len(val)),6-pos[:,::-1].argmax(1)]
                        elif method=='mode':
                            pred=np.stack([((val==i)&pos).sum(1) for i in range(4)],1).argmax(1)
                        else:pred=net(torch.LongTensor(a),last=True)[0][:,0].argmax(1).numpy()-110
                        rel.append(dict(kind=name,seed=seed,task=['recall','binding'][k],shift=shift,method=method,
                                        acc=(pred==y[:,0]-110).mean()))
    for name,data in [('transfer',rel),('belief',cases),('noise',hidden)]:
        pd.DataFrame(data).to_csv(root/(name+'.csv'),index=False)
    (root/'meta.json').write_text(json.dumps(dict(seconds=time.perf_counter()-tick,revision=git())))
if __name__=='__main__':run(Path(sys.argv[1]))
