"""Fresh development perturbations. Only execute fixed local arithmetic templates."""
from .study import torch,make,digest,json,Path,np,F,sys,time,git,lm_data
from stage3.structural import generate
from tokenizers import Tokenizer
import pandas as pd

def load(path):
    r=json.loads(path.read_text());c=r['config']
    model=make(r['kind'],c['d'],c['depth'],c['vocab'])
    assert r['weights_sha']==digest(path.with_suffix('.npz'))
    with np.load(path.with_suffix('.npz')) as z:
        model.load_state_dict({k:torch.tensor(v) for k,v in z.items()})
    return model.eval(),r

def exercises():
    tok=Tokenizer.from_file('cache/bpe.json')
    rng=np.random.default_rng(56447)
    for task in ('entity','induction','scope','arithmetic'):
        vocab='red blue black white'.split() if task=='entity' else list('0123')
        answers=[tok.encode(' '+v).ids for v in vocab]
        assert all(len(v)==1 for v in answers)
        questions=[];gold=[]
        for i in range(192):
            u=i%4;v=(u+int(rng.integers(1,4)))%4
            key,other=rng.choice(['Jane','John','Emma','Mary','Charles','James'],2,replace=False)
            a,b=vocab[u],vocab[v]
            if task=='entity':
                stem=f" {key} chose {a}. {other} chose {b}. {key} chose"
                label=u
            elif task=='induction':
                stem=f" {key} {a}, {other} {b}, {key} {a}, {other} {b}, {key}"
                label=u
            else:
                if task=='scope':
                    stem=f"x = {u}\ndef f():\n    x = {v}\n    return x\ny = f()\nresult = x\n# result ="
                else:
                    # Balanced output by choosing a random offset and solving for the initial value.
                    step=int(rng.integers(4))
                    stem=f"x = {(u-step)%4}\nx = (x + {step}) % 4\nresult = x\n# result ="
                env={'__builtins__':{}}
                exec(compile(stem,'<local generated arithmetic>','exec'),env)
                label=env['result'];assert label==u
            questions.append(tok.encode(stem).ids);gold.append(label)
        lens=torch.tensor(list(map(len,questions)))
        assert lens.max()<=64
        ids=torch.nn.utils.rnn.pad_sequence([torch.LongTensor(v) for v in questions],batch_first=True)
        yield task,ids,lens,torch.LongTensor(answers).flatten(),torch.LongTensor(gold)

def structural():
    for k in (0,1,2):
        for shift in (False,True):
            x,y=generate(k,np.random.default_rng(37826+11*k+int(shift)),384,shift)
            name=['recall','binding','graph'][k]+('_shift' if shift else '_iid')
            for variant in ('original','new_key','new_value','far','truncate','mirror'):
                z=x.copy()
                if variant=='new_key':
                    z[:,1:-1:2]+=90;z[:,-1]+=90
                if variant=='new_value':z[:,2:-1:2]+=65
                if variant=='far':
                    z=np.column_stack([z[:,:-1],np.full((len(z),48),97),z[:,-1]])
                if variant=='truncate':z=z[:,-7:]
                if variant=='mirror':
                    z[:,1:15]=z[:,1:15].reshape(-1,7,2)[:,:,::-1].reshape(-1,14)
                yield name,variant,torch.LongTensor(z),torch.LongTensor(y[:,0])
    for keys in (7,14,28,56):
        rng=np.random.default_rng(57241)
        codebook=np.setdiff1d(np.arange(9,110),[20,21,22,23])[:keys]
        names=codebook[rng.random((256,keys)).argsort(1)]
        values=rng.integers(4,size=names.shape)
        j=rng.integers(keys,size=256);i=np.arange(len(j))
        x=np.column_stack([np.ones(len(j),int),np.stack((names,values+20),2).reshape(len(j),-1),names[i,j]])
        for limit in [16,64,128]:
            yield 'size'+str(keys),'window'+str(limit),torch.LongTensor(x[:,-limit:]),torch.LongTensor(values[i,j]+110)

@torch.no_grad()
def main(root):
    root.mkdir(parents=True)
    torch.set_num_threads(3);start=time.perf_counter()
    tests=list(exercises());cases=list(structural())
    transfer=[];language=[];context=[];controls=[]
    for folder in ['language','mixed']:
        for p in sorted((root.parent/folder).glob('*-???.json')):
            m,r=load(p);key=dict(kind=r['kind'],seed=r['seed'])
            if folder=='language':
                for task,ids,lens,choices,y in tests:
                    # Read at each true final position. Trailing padding is strictly in the future.
                    zz=[]
                    for x,n in zip(ids.split(24),lens.split(24)):
                        z=m(x)[0][torch.arange(len(n)),n-1]
                        zz.append(z)
                    z=torch.cat(zz)
                    language.append(dict(**key,task=task,n=len(y),forced=float((z[:,choices].argmax(1)==y).double().mean()),
                        full=float((z.argmax(1)==choices[y]).double().mean()),nll=float(F.cross_entropy(z,choices[y]))))
                for domain,(x,y) in lm_data(r['config'],r['seed'])[1].items():
                    for end in (31,47,63):
                        a=torch.LongTensor(x[:,:end+1]);b=torch.LongTensor(y[:,end])
                        far=(a[:,:-8]==b[:,None]).any(1)&~(a[:,-8:]==b[:,None]).any(1)
                        for condition,ids in [('full',a),('eight',a[:,-8:]),('self',a[:,-1:])]:
                            z=m(ids,last=True)[0][:,0]
                            losses=F.cross_entropy(z,b,reduction='none')
                            context.append(dict(**key,task=domain,end=end,condition=condition,nll=float(losses.mean()),
                               far_n=int(far.sum()),far_sum=float(losses[far].sum())))
            else:
                for task,variant,x,y in cases:
                    if key['kind'] in ['Route','Random'] and variant in ['original','new_key']:
                        block=m.blocks[0]
                        probs=F.linear(block.norm(m.embed(x[:,-1])),block.control).softmax(-1)
                        controls.append(dict(**key,task=task,variant=variant,previous=float(probs[:,0].mean()),
                            match=float(probs[:,1].mean()),successor=float(probs[:,2].mean()),
                            entropy=float(-(probs*probs.clamp_min(1e-9).log2()).sum(1).mean())))
                    tick=time.perf_counter()
                    pred=torch.cat([m(a,last=True)[0][:,0].argmax(1) for a in x.split(64)])
                    elapsed=time.perf_counter()-tick
                    transfer.append(dict(**key,task=task,variant=variant,n=len(y),length=x.size(1),
                        accuracy=float((pred==y).double().mean()),cpu_s=elapsed))
            print(p.stem,round(time.perf_counter()-start,2),flush=True)
        for name,rows in [('transfer',transfer),('language',language),('context',context),('controls',controls)]:
            if rows:pd.DataFrame(rows).to_csv(root/(name+'.csv'),index=False)
    (root/'meta.json').write_text(json.dumps(dict(seconds=time.perf_counter()-start,revision=git())))
if __name__=='__main__':main(Path(sys.argv[1]))
