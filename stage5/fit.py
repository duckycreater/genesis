from stage4.study import fit, torch, protocol, time, sha, np, sys, Path, json, optimizer, make, lm_data, git
from .corpus import read

seeds=[601,607,613]
def language(c,seed,sources):
    train,_=lm_data(c,seed)
    dev={}
    for key,(_,ids) in sources.items():
        start=np.linspace(0,len(ids)-65,40,dtype=int)
        z=ids[start[:,None]+np.arange(65)]
        dev[key]=(z[:,:-1],z[:,1:])
    return train,dev

def fingerprint(pair,dev):
    return sha(b''.join(v.tobytes() for xy in [pair,*dev.values()] for v in xy))
def main(root,mode):
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32=False
    warm=make('B01',32,1,128).cuda()
    opt=optimizer(warm,.001)
    warm(torch.ones((2,8),dtype=torch.long,device='cuda'))[0].sum().backward()
    opt.step();torch.cuda.synchronize()
    del opt,warm
    if mode=='lm':
        sources=read()
        c=protocol['lm'].copy()
        kinds=['B01','A']
    else:
        from .paths import episodes
        c=dict(steps=160,batch=64,context=50,vocab=128,d=48,depth=2,lr=.001,checkpoints=[0,20,40,80,160])
        kinds=['B01','Follow','Role']
    for i,seed in enumerate(seeds):
        pair,dev=language(c,seed,sources) if mode=='lm' else episodes(c,seed)
        seen=set(map(bytes,pair[0]))
        for x,_ in dev.values():
            assert not seen.intersection(map(bytes,x))
        for k in kinds[i:]+kinds[:i]:
            fit(root,mode,k,seed,dict(c,models=kinds,seed=seed),pair,dev,fingerprint(pair,dev))
if __name__=='__main__':main(Path(sys.argv[1]),sys.argv[2])
