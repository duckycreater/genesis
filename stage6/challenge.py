"""Post-screen challenges. Never access a query outcome to choose a prediction."""
from .transfer import *
from .stream import Online,feats
import copy,pickle

def policy(m,bank,f,pairs,x,y,q):
    if m in ['raw','fresh']:
        p,*_=evaluate(m,bank,f,pairs,x[:32],y[:32],q)
        return p,32
    n=8 if m=='gate' else 16
    k='span' if m=='gate' else 'pooled'
    p,*_=evaluate(k,bank,f,pairs,x[:n-4],y[:n-4],x[n-4:n])
    if relative(p,y[n-4:n])>.01:k='fresh';n=32
    p,*_=evaluate(k,bank,f,pairs,x[:n],y[:n],q)
    return p,n

def mixed(r,bank):
    seed,f=r['seed'],r['family']
    rng=np.random.default_rng([seed,681])
    tasks=[(rel,i,e) for rel in REL for i in range(4) for e in ENC[:9]]
    rng.shuffle(tasks)
    for idx,(rel,ep,e) in enumerate(tasks):
        pairs,x,y,q,g=target(seed,f,rel,ep,e)
        for rep in range(3):
            for m in rng.permutation(['gate','pool_gate','fresh','raw']):
                t=clock();p,n=policy(m,bank,f,pairs,x,y,q);ns=clock()-t
                err=relative(p,g)
                tick=clock();del p;ns+=clock()-tick
                yield dict(seed=seed,family=f,idx=idx,task=rel,ep=ep,encoding=e,method=m,n=n,
                           rep=rep,hit=err<=.01,error=err,ns=ns,source=r['ns'] if m=='gate' else 0)

def sensitivity(r,bank):
    for e in ['affine','rotation','common','embed','loss','noisy']:
        for ep in range(4):
            (z,a),x,y,q,g=target(r['seed'],r['family'],'related',ep,e)
            for n in [0,2,4,6,7,12,-1]:
                pairs=(z[:n],a[:n]) if n>=0 else (z,np.roll(a,1,axis=0))
                p,*_=evaluate('span',bank,None,pairs,x[:4],y[:4],q)
                yield dict(seed=r['seed'],family=r['family'],episode=ep,encoding=e,anchors=n,error=relative(p,g))

def rollback(seed):
    rng=np.random.default_rng([seed,683])
    for i in range(24):
        net=Online('v2')
        for x in rng.choice([-1,1],(32,6)):net.observe(x,x[0],0)
        q=rng.choice([-1,1],(256,6));gold=q[:,0]
        t=clock();saved=copy.deepcopy(net);save=clock()-t
        for x in rng.choice([-1,1],(32,6)):net.observe(x,-x[0],0)
        for label,truth in [('stay',-gold),('return',gold)]:
            for method in ['current','rollback']:
                t=clock();m=copy.deepcopy(saved) if method=='rollback' else net
                guess=m.predict(q,0);ns=clock()-t
                yield dict(seed=seed,ep=i,next=label,method=method,accuracy=np.mean(guess==truth),
                    extra_bytes=len(pickle.dumps(saved)) if method=='rollback' else 0,ns=ns+(save if method=='rollback' else 0))

def programs(r,bank):
    rng=np.random.default_rng([r['seed'],684])
    for i in range(24):
        coeff=rng.normal(size=4);family=r['family']
        def direct(x):
            return grammar(x,family)@coeff
        def alternative(x):
            a,b=x[:,:3].T,x[:,3:].T
            if family=='dot':
                return coeff[3]+sum((coeff[2]*v+coeff[1]*u)*v+coeff[0]*u*u for u,v in zip(a,b))
            return coeff[3]+sum(b)*(coeff[1]+coeff[2]*sum(a))+coeff[0]*sum(a)
        x=rng.normal(size=(32,6))
        a=direct(x);b=alternative(x)
        assert np.allclose(a,b)
        for tag,p in [('refactor',b),('outside',b+x[:,0]*x[:,1]),('rare',b+(x[:,0]>2.5))]:
            for n in [4,8,32]:
                for method in ['direct','span','full']:
                    t=clock()
                    if method=='direct':delta=np.max(abs(a[:n]-p[:n]))
                    else:
                        z=phi(x[:n])
                        if method=='span':z=z@bank['U']
                        delta=np.linalg.norm(solve(z,a[:n])-solve(z,p[:n]))
                    yield dict(seed=r['seed'],family=family,ep=i,task=tag,n=n,method=method,ns=clock()-t,merged=delta<1e-7)
def main(root):
    t=clock();root.mkdir(parents=True);data={k:[] for k in ['mixed','anchors','programs','rollback']}
    src=root.parent/'source'
    for r in json.loads((src/'meta.json').read_text())['records']:
        p=src/('{}-{}.npz'.format(r['family'],r['seed']))
        assert digest(p)==r['sha']
        with np.load(p) as h:bank=dict(h)
        for k,fn in [('mixed',mixed),('anchors',sensitivity),('programs',programs)]:data[k].extend(fn(r,bank))
    for seed in SEEDS:data['rollback'].extend(rollback(seed))
    for k,v in data.items():pd.DataFrame(v).to_csv(root/(k+'.csv'),index=False)
    (root/'meta.json').write_text(json.dumps(dict(seconds=(clock()-t)*1e-9,revision=rev())))
if __name__=='__main__':
    with threadpool_limits(1):main(Path(sys.argv[1]))
