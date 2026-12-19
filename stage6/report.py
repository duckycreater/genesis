"""CPU-only reproduction, timing aggregation, quality pairing and diagnostic plots."""
from .acquire import *
import pandas as pd
from stage5.fit import read,language,fingerprint,torch
from stage4.transfer import load
from stage3.report import energy
from stage5.report import matched
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt

@torch.no_grad()
def replay(base):
    sources=read();runs=[];checks=[];curves=[];meters=[]
    for sub in ['language','semantic']:
        p=base/sub;log=json.loads((p/'run.json').read_text())
        assert log['exit']==0
        meters.append({**log,**energy(p)})
    for path in (base/'language').glob('*-???.json'):
        m,r=load(path);c=r['config']
        pair,dev=language(c,r['seed'],sources)
        assert fingerprint(pair,dev)==r['data_sha'] and r['status']=='complete'
        assert np.isfinite(r['steps']).all() and len(r['steps'])==120
        key=dict(kind=r['kind'],seed=r['seed'],group='language')
        for task,(x,y) in dev.items():
            p=torch.cat([m(a)[0] for a in torch.tensor(x).split(10)])
            loss=torch.nn.functional.cross_entropy(p.flatten(0,1),torch.tensor(y).flatten()).item()
            acc=(p.argmax(-1)==torch.tensor(y)).double().mean().item()
            a,b=r['curves'][-1]['dev'][task]
            checks.append(dict(**key,task=task,nll_gap=abs(loss-a),acc_gap=abs(acc-b)))
            assert abs(loss-a)<1e-4 and abs(acc-b)<1e-6
        dt=r['curves'][-1]['train_s']
        runs.append(dict(**key,path=path.as_posix(),sha=digest(path),weights=r['weights_sha'],data=r['data_sha'],revision=r['revision'],
                         params=r['params'],weights_bytes=r['weights_bytes'],state_bytes=r['cache_bytes'],peak=r['peak_bytes'],
                         inputs=153600,steps=c['steps'],GF=r['flop_per_update']*120/1e9,inputs_s=153600/dt,train_s=dt,wall_s=r['wall_s']))
        for v in r['curves']:
            for name,(loss,acc) in v['dev'].items():
                curves.append(dict(**key,task=name,nll=loss,accuracy=acc,step=v['step'],inputs=v['step']*1280,
                    train_s=v['train_s'],elapsed_s=v['elapsed_s'],GF=v['step']*r['flop_per_update']/1e9))
    assert len(checks)==36 and len(runs)==6
    return dict(runs=runs,meters=meters,curves=curves,replay=checks)

def sustained(t):
    ix=np.flatnonzero(t>=0)
    if len(ix) and ix[-1]==len(t)-1:return None
    return int(ix[-1]+2) if len(ix) else 1
def economics(base):
    first=pd.read_csv(base/'transfer2/first.csv')
    first=first[(first.rel=='related')&~first.encoding.isin(['loss','noisy','unpaired'])]
    costs=[]
    for (s,f),x in first.groupby(['seed','family']):
        a=x.pivot(index=['ep','encoding'],columns='method',values='ns')
        pre=x.query("method=='span'").pre_ns.iloc[0]
        for m in ['fixed','fresh','raw','pooled']:
            assert a[[m,'span']].notna().all().all()
            diff=pre+(a.span-a[m]).cumsum()
            costs.append(dict(seed=s,family=f,baseline=m,n=len(a),span_ns=pre+a.span.sum(),base_ns=a[m].sum(),
                             break_even=sustained(diff.to_numpy())))
    d=pd.read_csv(base/'stream/catalyst.csv')
    execs=[]
    for (seed,task),v in d.groupby(['seed','task']):
        a=v.groupby(['batch','method']).ns.median().unstack()
        for k in ['whole','prefix','modulate']:
            ok=v[v.method==k].correct.all()
            execs.append(dict(seed=seed,task=task,method=k,valid=ok,ns=a[k].iloc[-1],direct=a.direct.iloc[-1],
                break_even=sustained((a[k]-a.direct).to_numpy()) if ok else None))
    d=pd.read_csv(base/'challenge/mixed.csv')
    a=d.groupby(['seed','family','idx','method'])[['hit','ns','source','n']].median().reset_index()
    out=a.groupby(['seed','family','method']).agg({'hit':'sum','n':'sum','source':'max','ns':'sum'}).reset_index()
    out['total_ms']=(out.source+out.ns)/1e6
    return dict(breakeven=costs,execution=execs,lifetime=out)
def chart(base,root,frames):
    fig,axes=plt.subplots(2,2,figsize=(11,7.5),layout='constrained')
    navy,teal,rust,sky='#283951','#007F70','#BA4C2F','#7482A4'
    a,b,c,d=axes.flat
    df=pd.read_csv(base/'challenge/anchors.csv')
    df=df[df.anchors>=0].assign(hit=df[df.anchors>=0].error<=.01)
    for col,name,text,marker in [(teal,'affine','Affine','o'),(sky,'common','Shared rotation','s'),(rust,'loss','Lossy','x')]:
        y=df[df.encoding==name].groupby('anchors').hit.mean()
        a.plot(y.index,100*y,color=col,label=text,marker=marker,ls='--' if name=='common' else '-')
    a.set(xlabel='Paired landmarks',ylabel='Tasks meeting threshold (%)',xticks=[0,2,4,6,7,12])
    a.set_title('Four labels need enough calibration',loc='left',weight='bold')
    a.legend(frameon=False,fontsize=8)
    t=frames['lifetime'].groupby('method').total_ms.sum()
    labels=['raw','fresh','pool_gate','gate']
    bars=b.barh(['Raw fit','Aligned fit','Pooled gate','Learned gate'],t.loc[labels],color=[navy,sky,sky,teal])
    b.bar_label(bars,fmt='%.1f',padding=4);b.set_xlim(0,t.max()*1.2)
    b.set_xlabel('Total CPU time (ms)');b.set_title('All four policies solved 648 tasks',loc='left',weight='bold')
    q=pd.read_csv(base/'identity/signature.csv')
    for col,k in [(rust,'rare'),(sky,'partial'),(teal,'context')]:
        y=q[(q.method=='behavior')&(q.case==k)].groupby('n').merged.mean()
        c.plot(y.index,y*100,marker='o',color=col,label=k.capitalize())
    c.set(xlabel='Distinct inputs probed out of 64',ylabel='False equivalence (%)',xticks=[2,8,32,64])
    c.set_title('Rare disagreements survive sampling',loc='left',weight='bold')
    c.legend(frameon=False,fontsize=8)
    q=pd.read_csv(base/'stream/retention.csv')
    for col,k in [(teal,'v2'),(navy,'current'),(rust,'replay')]:
        y=q[(q.method==k)&(q.n==32)].groupby('step').retained.mean()
        d.plot(y.index+1,y*100,marker='o',color=col,ls='--' if k=='current' else '-',label={'v2':'Two versions','current':'Current only','replay':'Replay'}[k])
    d.set(xlabel='Block (hidden change at 8)',ylabel='Original accuracy (%)',xticks=list(range(1,10)))
    d.set_title('Retention depends on observable context',loc='left',weight='bold')
    d.legend(frameon=False,fontsize=8,loc='lower center')
    for ax in axes.flat:ax.spines[['right','top']].set_visible(False)
    fig.suptitle('Stage 6   /   Representation transfer and lifetime cost',fontsize=16)
    fig.savefig(root/'decision.png',dpi=125)

def main(root):
    t=clock();root.mkdir(parents=True);torch.set_num_threads(3)
    frames={**replay(root.parent),**economics(root.parent)}
    frames['matched']=matched(pd.DataFrame(frames['curves']))
    for k,v in frames.items():pd.DataFrame(v).to_csv(root/(k+'.csv'),index=False)
    chart(root.parent,root,frames)
    (root/'meta.json').write_text(json.dumps(dict(seconds=(clock()-t)*1e-9,revision=rev())))
if __name__=='__main__':main(Path(sys.argv[1]))
