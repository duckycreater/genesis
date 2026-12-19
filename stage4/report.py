"""Independent CPU evaluation of exported weights. No local optimizer state required."""
from .transfer import load
from .study import torch,sys,time,np,json,git,sha,digest,lm_data,products,Path,F
from stage3.report import energy
from stage3.structural import build
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

@torch.no_grad()
def collect(base):
    runs=[];curves=[];meters=[];replay=[]
    for prefix in ('','role'):
        for group in ['pilot','language','mixed','bench']:
            if prefix and group=='bench':continue
            folder=base/prefix/group
            meter=dict(**json.loads((folder/'run.json').read_text()),**energy(folder))
            assert meter['exit']==0
            meter['folder']=folder.relative_to(base).as_posix()
            meters.append(meter)
            for path in sorted(folder.glob('*-???.json')):
                net,r=load(path)
                k=r['kind'];seed=r['seed'];c=r['config'];n=c['steps'];mixed=group=='mixed'
                pair,dev=build(seed,c) if mixed else lm_data(c,seed)
                assert sha(b''.join(v.tobytes() for row in [pair,*dev.values()] for v in row))==r['data_sha']
                seen=set(map(bytes,pair[0].reshape(-1,c['context'])))
                for name,(x,y) in dev.items():
                    assert not seen.intersection(map(bytes,x))
                    if mixed:seen.update(map(bytes,x))
                    logits=torch.cat([net(t,last=mixed)[0] for t in torch.LongTensor(x).split(20)])
                    loss=float(F.cross_entropy(logits.flatten(0,1),torch.LongTensor(y).flatten()))
                    acc=float((logits.argmax(-1)==torch.LongTensor(y)).double().mean())
                    a,b=r['curves'][-1]['dev'][name]
                    replay.append(dict(group=group,kind=k,seed=seed,task=name,nll_gap=abs(loss-a),acc_gap=abs(acc-b)))
                assert r['status']=='complete' and n==len(r['steps']) and np.isfinite(r['steps']).all()
                assert r['params']==sum(v.numel() for v in net.parameters())
                assert products(net,c,k,mixed)==r['flop_per_update']
                assert c['checkpoints']==[v['step'] for v in r['curves']]
                key=dict(group=group,kind=k,seed=seed)
                inputs=c['context']*c['batch']
                train=r['curves'][-1]['train_s']
                runs.append(dict(**key,path=path.as_posix(),sha=digest(path),checkpoint=r['checkpoint'],
                    weights_sha=r['weights_sha'],params=r['params'],active=r['weights_bytes']//4,
                    revision=r['revision'],data=r['data_sha'],steps=n,inputs=n*inputs,targets=n*c['batch'] if mixed else n*inputs,
                    train_s=train,wall_s=r['wall_s'],inputs_s=n*inputs/train,GF=n*r['flop_per_update']/1e9,
                    peak_mib=r['peak_bytes']/2**20,clip=(np.array(r['steps'])[:,2]>1).mean(),
                    state_bytes=r['cache_bytes'],weights_bytes=r['weights_bytes'],
                    prefill_ms=r['prefill_ms'][0],decode_ms=r['decode_ms'][0],p95=r['decode_ms'][1],tokens_s=1000/r['decode_ms'][0]))
                for v in r['curves']:
                    j=v['step']
                    for name,(nll,acc) in v['dev'].items():
                        curves.append(dict(**key,task=name,step=j,inputs=inputs*j,train_s=v['train_s'],elapsed_s=v['elapsed_s'],
                             warm_s=v['elapsed_s']-r['curves'][0]['elapsed_s'],GF=j*r['flop_per_update']/1e9,nll=nll,acc=100*acc))
                print(folder.name,path.stem,flush=True)
    runs=pd.DataFrame(runs)
    assert len(runs)==56 and runs.groupby(['group','seed']).data.nunique().max()==1
    return dict(runs=runs,curves=pd.DataFrame(curves),meters=pd.DataFrame(meters),replay=pd.DataFrame(replay))

def matched(curves):
    out=[];th=[]
    for group,x in curves.groupby('group'):
        if group=='pilot':continue
        for col in ['inputs','GF','train_s','warm_s','elapsed_s']:
            limit=x.groupby(['kind','seed'])[col].max().min()
            for (task,k,seed),q in x.groupby(['task','kind','seed']):
                if col=='inputs':
                    passed=q[q.acc>=70] if group=='mixed' else q[q.nll<=(8.3 if task=='text' else 8.5)]
                    row=(passed if len(passed) else q).iloc[0 if len(passed) else -1]
                    th.append(dict(group=group,task=task,kind=k,seed=seed,hit=len(passed)>0,
                            inputs=row.inputs,steps=row.step,GF=row.GF,train_s=row.train_s,elapsed_s=row.elapsed_s))
                for fraction in [.25,.5,1.]:
                    t=limit*fraction
                    if t<q[col].min():continue
                    assert q[col].is_monotonic_increasing and t<=q[col].max()
                    out.append(dict(group=group,kind=k,task=task,seed=seed,budget=col,fraction=fraction,amount=t,
                              acc=np.interp(t,q[col],q.acc),nll=np.interp(t,q[col],q.nll)))
    d=pd.DataFrame(out)
    # Exclude whole comparisons if a run lacks support at this time.
    d=d[d.groupby(['group','budget','fraction','task']).seed.transform('size')==24]
    return d,pd.DataFrame(th)

def figure(x,root):
    fig,axes=plt.subplots(2,3,figsize=(13.5,7),layout='constrained')
    for ax,task,title in zip(axes.flat,['text','code','binding_iid','recall_shift','erase_shift','count_shift'],
                           ['English','Code','Rewritten binding','First key recall','Overwrite','Saturating count']):
        metric='nll' if task in ['text','code'] else 'acc'
        for k,color in zip(['B01','A','Hard','Follow','Random','Route','Role','Uniform'],
                     ['#1d3245','#a77722','#86878c','#008072','#c091ad','#b23c2e','#395ab1','#81813e']):
            v=x[(x.group!='pilot')&(x.task==task)&(x.kind==k)]
            means=v.groupby('inputs')[metric].mean()
            ax.plot(means.index/1000,means,label=k,color=color,lw=1.8,linestyle='--' if k in ('Random','Follow','A') else '-')
        ax.set_title(title,loc='left',weight='bold');ax.grid(axis='y',alpha=.2)
        ax.set_ylabel('Nats per token' if metric=='nll' else 'Accuracy (%)')
        if metric=='acc':ax.set_ylim(-2,104)
        ax.spines[['top','right']].set_visible(False)
    axes[0,0].legend(loc='upper right',ncol=2,frameon=False,fontsize=8)
    fig.suptitle('Stage 4 development curves  /  means across three paired seeds',fontsize=15)
    fig.supxlabel('Training inputs (thousands)')
    fig.savefig(root/'curves.png',dpi=110)
    plt.close(fig)

def main(root):
    start=time.perf_counter();torch.set_num_threads(3)
    root.mkdir(parents=True)
    data=collect(root.parent)
    data['matched'],data['thresholds']=matched(data['curves'])
    for k,v in data.items():v.to_csv(root/(k+'.csv'),index=False)
    figure(data['curves'],root)
    print(data['replay'][['nll_gap','acc_gap']].max())
    (root/'meta.json').write_text(json.dumps(dict(seconds=time.perf_counter()-start,revision=git())))
    assert data['replay'].nll_gap.max()<1e-4 and data['replay'].acc_gap.max()<1e-6
if __name__=='__main__':main(Path(sys.argv[1]))
