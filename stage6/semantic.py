"""E68. Code execution is restricted to the locally generated arithmetic templates below."""
import ast
from stage5.text import predict,timing,Tokenizer,load
from stage5.fit import read,language,fingerprint,torch
from .acquire import *
import pandas as pd

def binary(code):
    env={'__builtins__':{}}
    exec(compile(code,'<fixed local arithmetic>','exec'),env)
    assert env['r'] in (0,1)
    return int(env['r'])

def questions(sources):
    rng=np.random.default_rng(684)
    for i in range(64):
        y=i%2;d=i//2+2
        a=d*2+y;b=(d+1)*2+1-y
        for task,code in [
            ('original',f'x={a}\ny={b}\nr=x%2'),
            ('renamed',f'lup={a}\nzov={b}\nr=lup%2'),
            ('reordered',f'y={b}\nx={a}\nr=x%2'),
            ('equivalent',f'x={a}\ny={b}\nr=x-2*(x//2)'),
            ('scope',f'x={a}\ndef f():\n x={b}\n return x\ny=f()\nr=x%2'),
            ('composition',f'f=lambda x:x+2\ng=lambda x:x%2\nr=g(f({a}))'),
            ('same_function',f'f=lambda x:x%2\ng=lambda x:(x+{2*d+1-y})%2\nr=(f(0)==g(0) and f(1)==g(1))')]:
            assert binary(code)==y
            yield task,i,code+'\n# r =',y
        u,v,w=rng.choice(['John','Susan','Mary','Paul','Emma','Jane','Tom','Ben','Ella','James'],3,replace=False)
        name=u if y else w
        yield 'relation',i,f'{u} is older than {v}. {v} is older than {w}. Is {name} older than {v}? Yes=1 No=0. Answer =',y
        yield 'transitive',i,f'{u} is older than {v}. {v} is older than {w}. Is {name} older than {w if y else u}? Yes=1 No=0. Answer =',y
    # Only inspect syntax of inert sources. Extract actual comparison predicates plus grounded values.
    for tag,pattern,field in [('code_flask','value is None','value'),('code_requests','body is not None','body'),('code_attrs','factory is not None','factory')]:
        expr=next(ast.unparse(n) for n in ast.walk(ast.parse(sources[tag][0])) if isinstance(n,ast.Compare) and ast.unparse(n)==pattern)
        for j,value in enumerate(('None','7')):
            y=int((value=='None')==('not' not in expr))
            yield 'predicate_'+tag,j,f'{field}={value}\nr=int({expr})\n# r =',y
    excerpts=[
        ('text_84','This man, whose name was Beaufort, was of a proud and unbending disposition','Beaufort','Justine','proud'),
        ('text_98','Hailing his softened tone and manner, his daughter fell upon her knees before him','his daughter','his father','on her knees'),
        ('text_1661','This is my friend and colleague, Dr. Watson','Watson','the King','the colleague')]
    for tag,quote,yes,no,pred in excerpts:
        assert quote in ' '.join(sources[tag][0].split())
        for j,who in enumerate([no,yes]):
            yield 'passage_'+tag,j,f'{quote}. Does this describe {who} as {pred}? Yes=1 No=0. Answer =',j

def tokens(sources):
    tok=Tokenizer.from_file('cache/bpe.json')
    pairs=[tok.encode(' '+str(i)).ids for i in [0,1]]
    assert all(len(a)==1 for a in pairs)
    items=list(questions(sources))
    ids=[torch.tensor(tok.encode(s).ids) for _,_,s,_ in items]
    sizes=torch.tensor(list(map(len,ids)))
    assert sizes.max()<=64,(sizes.max(),items[int(sizes.argmax())])
    return items,torch.nn.utils.rnn.pad_sequence(ids,batch_first=True),sizes,torch.tensor(pairs).flatten()

@torch.no_grad()
def main(root):
    t=clock();sources=read()
    items,ids,sizes,choices=tokens(sources)
    rows=[];bench=[];losses=[]
    gold=torch.tensor([z[-1] for z in items])
    modes=['plain','frequency','one','suffix']
    for path in sorted((root.parent/'language').glob('*-???.json')):
        m,r=load(path);m.cuda();key=dict(kind=r['kind'],seed=r['seed'])
        pair,dev=language(r['config'],r['seed'],sources)
        assert fingerprint(pair,dev)==r['data_sha']
        for task,(x,y) in dev.items():
            for j,a in enumerate(torch.tensor(x,device='cuda').split(10)):
                p=m(a)[0];b=torch.tensor(y[j*10:(j+1)*10],device='cuda')
                for mode in modes:
                    z=predict(a,p,mode)
                    losses.append(dict(**key,task=task,chunk=j,mode=mode,nll=-z.gather(-1,b[...,None]).log().mean().item(),
                        acc=(z.argmax(-1)==b).float().mean().item()))
        for start in range(0,len(ids),16):
            x=ids[start:start+16].cuda();n=sizes[start:start+16].cuda()
            logits=m(x)[0][torch.arange(len(x)),n-1]
            for mode in modes+['counts','last']:
                p=logits.softmax(-1)[:,choices].cpu()
                for j,l in enumerate(n.tolist()):
                    i=start+j;task,k,prompt,y=items[i]
                    u=ids[i,:l]
                    if mode in ('counts','last'):
                        counts=(u[:,None]==choices).float()
                        v=(counts.sum(0)+1) if mode=='counts' else ((counts*torch.arange(1,l+1)[:,None]).amax(0)+1)
                    elif mode=='plain':v=p[j]
                    else:v=predict(x[j:j+1,:l],logits[j:j+1,None],mode,True)[0,0,choices].cpu()
                    prob=(v/v.sum()).double()
                    rows.append(dict(**key,mode=mode,task=task,item=k,tokens=l,y=y,p1=prob[1].item(),
                        correct=int(prob.argmax()==y),loss=-prob[y].log().item()))
        for size in [1,16]:
            a=torch.tensor(dev['text_84'][0][:size],device='cuda')
            _,h=m(a[:,:-1])
            for mode in modes:
                def full():return predict(a,m(a)[0],mode)
                def step():return predict(a,m.step(a[:,-1],h)[0].reshape(size,1,-1),mode,True)
                assert torch.allclose(full()[:,-1:],step(),atol=1e-5)
                torch.cuda.reset_peak_memory_stats()
                pre=timing(full,5,25)[0];d=timing(step,5,25)[0]
                bench.append(dict(**key,batch=size,mode=mode,prefill_ms=pre,decode_ms=d,rate=1000*size/d,peak=torch.cuda.max_memory_allocated()))
        print(path.stem,flush=True)
    for name,v in [('answers',rows),('scores',losses),('bench',bench)]:pd.DataFrame(v).to_csv(root/(name+'.csv'),index=False)
    (root/'meta.json').write_text(json.dumps(dict(seconds=(clock()-t)*1e-9,revision=rev())))
if __name__=='__main__':main(Path(sys.argv[1]))
