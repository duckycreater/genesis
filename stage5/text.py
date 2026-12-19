"""E58. Predict from prefix positions only. Source files parsed but never executed."""
import ast,re
import pandas as pd
from stage4.transfer import load,exercises,Tokenizer
from stage4.study import timing
from .fit import *

methods=['plain','frequency','one','suffix','broken']
def predict(x,z,mode,last=False):
    p=z.softmax(-1)
    if mode=='plain':return p
    n=x.size(1)
    pos=torch.arange(n,device=x.device)
    i=pos[-1:] if last else pos
    past=pos<i[:,None]
    same=(x[:,i,None]==x[:,None,:])&past
    links=past.expand(x.size(0),-1,-1) if mode=='frequency' else same
    if mode in ('suffix','broken'):
        for j in range(1,4):
            same=same&(x[:,(i-j).clamp_min(0),None]==x[:,None,(pos-j).clamp_min(0)])&(pos>=j)
            links=torch.where(same.any(-1,keepdim=True),same,links)
    # Keep identical selection and counting work, shift successors to predecessor tokens.
    dest=x.roll(-1,1) if mode!='broken' else x
    m=links.float()
    c=m.sum(-1,keepdim=True)
    return (p*(1-.2*(c>0))).scatter_add_(-1,dest[:,None,:].expand_as(m),.2*m/c.clamp_min(1))

def natural(sources):
    tok=Tokenizer.from_file('cache/bpe.json')
    train=Path('cache')
    src=json.loads(Path('stage5/sources.json').read_text())[1]
    known=set(re.findall(r'\w+',(train/sha(src['url'].encode())).read_text(encoding='utf8')))
    for key,(s,_) in sources.items():
        out={}
        def push(tag,offset,word):
            # Re-tokenize the prefix to avoid leaking BPE boundaries across the target.
            before=s[max(0,offset-360):offset]
            space=' ' if before.endswith(' ') else ''
            ids=tok.encode(before[:-1] if space else before).ids
            if len(ids)>=64:
                out.setdefault(tag,[]).append(ids[-64:]+tok.encode(space+word).ids[:1])
        if key.startswith('code'):
            lines=s.splitlines(keepends=True)
            offset=np.cumsum([0]+list(map(len,lines)))
            tree=ast.parse(s)
            for fn in ast.walk(tree):
                if not isinstance(fn,(ast.FunctionDef,ast.AsyncFunctionDef)):continue
                args={a.arg for a in fn.args.args+fn.args.kwonlyargs}
                stack=list(fn.body)
                while stack:
                    u=stack.pop()
                    if isinstance(u,(ast.FunctionDef,ast.ClassDef,ast.AsyncFunctionDef,ast.Lambda)):continue
                    stack.extend(ast.iter_child_nodes(u))
                    if isinstance(u,ast.Name) and isinstance(u.ctx,ast.Load) and u.id in args:
                        off=offset[u.lineno-1]+len(lines[u.lineno-1].encode()[:u.col_offset].decode())
                        assert s.startswith(u.id,off)
                        push('argument',off,u.id)
                        if u.id not in known:push('new_name',off,u.id)
        else:
            for m in re.finditer(r'\b[A-Z][a-z]+ ([A-Z][a-z]{2,})\b',s):
                if m.group() in s[max(0,m.start()-5000):m.start()]:push('name_pair',m.start(1),m[1])
        for task,rows in out.items():
            v=torch.tensor(rows[:96])
            yield key+'_'+task,v[:,:-1],torch.full((len(v),),64),None,v[:,-1]

@torch.no_grad()
def main(root):
    start=time.perf_counter()
    sources=read()
    tests=[*exercises(),*natural(sources)]
    scores=[];bench=[]
    for path in sorted((root.parent/'language').glob('*-???.json')):
        model,r=load(path);model.cuda()
        pair,dev=language(r['config'],r['seed'],sources)
        assert fingerprint(pair,dev)==r['data_sha']
        cases=[(task,torch.tensor(x),None,None,torch.tensor(y)) for task,(x,y) in dev.items()]
        for task,x,lens,choices,y in cases+tests:
            y=y.cuda()
            if lens is not None:lens=lens.cuda()
            for j,a in enumerate(x.cuda().split(16)):
                z=model(a)[0]
                for method in methods:
                    p=predict(a,z,method)
                    gold=y[16*j:16*j+len(a)]
                    if lens is not None:p=p[torch.arange(len(a)),lens[16*j:16*j+len(a)]-1]
                    if choices is not None:p=p[:,choices];p=p/p.sum(-1,keepdim=True)
                    loss=-p.gather(-1,gold[...,None]).log().sum().item()
                    correct=(p.argmax(-1)==gold).sum().item()
                    scores.append(dict(seed=r['seed'],model=r['kind'],method=method,task=task,chunk=j,
                        n=gold.numel(),loss=loss,correct=correct))
        for b in [1,16]:
            x=torch.tensor(dev['text_84'][0][:b],device='cuda')
            _,h=model(x[:,:-1])
            for mode in methods:
                def full():return predict(x,model(x)[0],mode)
                def step():return predict(x,model.step(x[:,-1],h)[0].reshape(b,1,-1),mode,True)
                assert torch.allclose(full()[:,-1:],step(),atol=1e-5)
                torch.cuda.reset_peak_memory_stats()
                a=timing(full,4,16)[0];d=timing(step,4,16)[0]
                bench.append(dict(seed=r['seed'],model=r['kind'],method=mode,batch=b,prefill_ms=a,
                    decode_ms=d,tokens_s=b*1000/d,peak=torch.cuda.max_memory_allocated(),extra_state=0 if mode=='plain' else b*64*8))
        print(path.stem,round(time.perf_counter()-start,1))
    for tag,rows in [('scores',scores),('bench',bench)]:pd.DataFrame(rows).to_csv(root/(tag+'.csv'),index=False)
if __name__=='__main__':main(Path(sys.argv[1]))
