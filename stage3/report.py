"""Verify hashes, data, results, then summarize matched budgets. Writes new folder only."""
from .probes import loaded
from .study import *
from .structural import build
import csv,datetime
def energy(p):
    path=p/'power.csv'
    rows=list(csv.reader(path.open()))[1:]
    truncated=int(len(rows[-1])!=6)
    if truncated:rows.pop()
    assert all(len(r)==6 for r in rows)
    t=np.array([datetime.datetime.strptime(r[0],'%Y/%m/%d %H:%M:%S.%f').timestamp() for r in rows])
    w=np.array([float(r[1]) for r in rows])
    return dict(folder=p.name,power_sha=digest(path),incomplete_last=truncated,telemetry_s=t[-1]-t[0],
        gpu_j=float(np.trapz(w,t)),max_W=w.max(),mean_util_pct=np.mean([float(r[2]) for r in rows]),
        max_C=max(int(r[3]) for r in rows))

import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

def collect(base):
    records=[];curves=[]
    for group in ['pilot','language','mixed']:
        for path in sorted((base/group).glob('*-???.json')):
            net,r=loaded(path)
            k=r['kind'];seed=r['seed'];c=r['config'];n=c['steps'];mixed=group=='mixed'
            pair,dev=build(seed,c) if mixed else lm_data(c,seed)
            assert sha(b''.join(v.tobytes() for row in [pair,*dev.values()] for v in row))==r['data_sha']
            seen=set(map(bytes,pair[0].reshape(-1,c['context'])))
            for x,y in dev.values():
                assert not seen.intersection(map(bytes,x))
                if mixed:seen.update(map(bytes,x))
            assert r['status']=='complete' and n==len(r['steps']) and np.isfinite(r['steps']).all()
            assert r['params']==sum(v.numel() for v in net.parameters())
            assert products(net,c,k,mixed)==r['flop_per_update']
            assert c['checkpoints']==[v['step'] for v in r['curves']]
            key=dict(group=group,kind=k,seed=seed)
            a=c['context']*c['batch']
            train=r['curves'][-1]['train_s']
            records.append(dict(**key,path=path.as_posix(),sha=digest(path),checkpoint=r['checkpoint'],params=r['params'],
                revision=r['revision'],data=r['data_sha'],steps=n,inputs=n*a,targets=n*c['batch'] if mixed else n*a,
                train_s=train,wall_s=r['wall_s'],inputs_s=n*a/train,GF=n*r['flop_per_update']/1e9,
                peak_mib=r['peak_bytes']/2**20,clip=(np.array(r['steps'])[:,2]>1).mean(),
                prefill_ms=r['prefill_ms'][0],decode_ms=r['decode_ms'][0],p95=r['decode_ms'][1],tokens_s=1000/r['decode_ms'][0]))
            for curve in r['curves']:
                j=curve['step']
                for name,(nll,acc) in curve['dev'].items():
                    curves.append(dict(**key,task=name,step=j,inputs=a*j,train_s=curve['train_s'],elapsed_s=curve['elapsed_s'],
                        warm_s=curve['elapsed_s']-r['curves'][0]['elapsed_s'],GF=j*r['flop_per_update']/1e9,nll=nll,acc=100*acc))
    runs=pd.DataFrame(records)
    assert len(runs)==35 and runs.groupby(['group','seed']).data.nunique().max()==1
    return runs,pd.DataFrame(curves)

def match(curves):
    out=[]
    for group,x in curves.groupby('group'):
        if group=='pilot':continue
        for col in ['inputs','GF','train_s','warm_s']:
            limit=x.groupby(['kind','seed'])[col].max().min()
            for (task,k,seed),q in x.groupby(['task','kind','seed']):
                for fraction in [.25,.5,1]:
                    t=limit*fraction
                    assert q[col].is_monotonic_increasing and q[col].min()<=t<=q[col].max()
                    out.append(dict(group=group,kind=k,task=task,seed=seed,budget=col,fraction=fraction,amount=t,
                         acc=np.interp(t,q[col],q.acc),nll=np.interp(t,q[col],q.nll)))
    return pd.DataFrame(out)

def graph(curves,root):
    fig,axes=plt.subplots(2,3,figsize=(13,7),layout='constrained')
    for ax,task in zip(axes.flat,['text','code','recall_shift','binding_iid','erase_shift','filter_shift']):
        metric='nll' if task in ('text','code') else 'acc'
        for k,color in zip(cfg['models'],['#273654','#ac5b17','#955693','#078797','#177342']):
            v=curves[(curves.group!='pilot')&(curves.task==task)&(curves.kind==k)]
            for _,s in v.groupby('seed'):ax.plot(s.inputs/1000,s[metric],color=color,alpha=.18,lw=1)
            s=v.groupby('inputs')[metric].mean()
            ax.plot(s.index/1000,s,color=color,lw=2,label=k)
        name=dict(text='English',code='Source code',recall_shift='First key recall',binding_iid='Rewritten binding',erase_shift='Overwrite',filter_shift='Continuous filter')[task]
        ax.set_title(name,loc='left',weight='bold')
        ax.set_ylabel('Nats per token' if metric=='nll' else 'Accuracy (%)')
        if metric=='acc':ax.set_ylim(0,101)
        ax.grid(axis='y',alpha=.2);ax.spines[['top','right']].set_visible(False)
    axes[0,0].legend(ncol=2,fontsize=8,frameon=False)
    fig.supxlabel('Training inputs (thousands)')
    fig.suptitle('Stage 3 development curves   /   mean and three paired seeds',fontsize=15)
    fig.savefig(root/'curves.png',dpi=120)

def main(root):
    tick=time.perf_counter()
    torch.set_num_threads(2)
    root.mkdir(parents=True)
    runs,curves=collect(root.parent)
    paired=match(curves)
    meters=[]
    for folder in ['pilot','language','mixed','bench']:
        p=root.parent/folder
        meters.append(dict(**json.loads((p/'run.json').read_text()),**energy(p)))
    for name,d in [('runs',runs),('curves',curves),('matched',paired),('meters',pd.DataFrame(meters))]:
        d.to_csv(root/(name+'.csv'),index=False)
    print(runs.groupby('group')[['steps','inputs','targets','train_s','wall_s','GF']].sum())
    graph(curves,root)
    (root/'meta.json').write_text(json.dumps(dict(seconds=time.perf_counter()-tick,revision=git())))
if __name__=='__main__':main(Path(sys.argv[1]))
