"""Rebuild development reports without touching Stage 1 or reserved test sets."""
import json,hashlib,sys,time
import numpy as np
import pandas as pd
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
from .tasks import cfg,build,families
from report import energy

base=Path('results/s2')
colors=['#334058','#d18117','#007e7c','#9d4562','#604fbb']
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def load(p):return json.loads(p.read_text())
def write(name,x):
    pd.DataFrame(x).to_csv(base/(name+'.csv'),index=False,float_format='%.9g')

def collect(groups):
    rows=[];records=[];meters=[]
    for group in groups:
        folder=base/group
        meta=load(folder/'run.json')
        meters.append(dict(**meta,**energy(folder)))
        for p in sorted(folder.glob('*-???.json')):
            d=load(p)
            assert digest(p.with_suffix('.pt'))==d['checkpoint']
            k=d['kind'];c=d['config']
            dur=np.array(d['steps'])[:,3]
            key=dict(group=group,kind=k,seed=d['seed'])
            total=d['flop_per_update']*c['steps']/1e9
            records.append(dict(**key,path=p.as_posix(),revision=d['revision'],sha=digest(p),checkpoint=d['checkpoint'],
                data=d['data_sha'],params=d['params'],inputs=c['steps']*c['batch']*c['context'],
                targets=c['steps']*c['batch']*(c['context'] if group=='language' else 1),
                train_s=dur.sum(),total_s=d['wall_s'],train_GF=total,
                train_inputs_s=c['batch']*c['context']/dur[20:].mean(),
                peak_MiB=d['peak_bytes']/2**20,clip=(np.array(d['steps'])[:,2]>c.get('clip',1)).mean(),
                train_ms=np.median(dur[20:])*1000,prefill_ms=d['prefill_ms'][0],decode_ms=d['decode_ms'][0],
                decode_p95_ms=d['decode_ms'][1],decode_tps=1000/d['decode_ms'][0],block_ms=d.get('block_ms',[None])[0],
                mixer_ms=d.get('mixer_ms',[None])[0]))
            for pt in d['curves']:
                common=dict(**key,step=pt['step'],inputs=pt['step']*c['batch']*c['context'],train_s=pt['train_s'],
                            train_GF=pt['step']*d['flop_per_update']/1e9)
                for name,(loss,acc) in pt['dev'].items():
                    rows.append(dict(**common,task=name,nll=loss,accuracy=100*acc))
    records=pd.DataFrame(records)
    assert records.groupby(['group','seed']).data.nunique().max()==1
    write('runs',records);write('curves',rows);write('telemetry',meters)
    return pd.DataFrame(rows),records

def analyze(df):
    x=df.query("group=='mixed'").copy()
    threshold=[];controls=[];null=[]
    for seed in cfg['seeds']:
        pair,dev,fp=build(seed)
        seen=set()
        sizes={}
        for step in cfg['checkpoints']:
            for row in pair[0][:step].reshape(-1,10):seen.add(row.tobytes())
            sizes[step]=len(seen)
        for i,name in enumerate(families):
            y=pair[1][:,i*16:(i+1)*16].flatten()
            for split in ['iid','ood']:
                target=dev[name+'_'+split][1].flatten()
                null.append(dict(seed=seed,task=name+'_'+split,train_majority_on_dev=100*(target==np.bincount(y).argmax()).mean(),uniform=100/[6,5,4,4,4,5,6,4][i]))
        for (k,key),r in x[x.seed==seed].groupby(['kind','task']):
            at=r[r.accuracy>=70]
            hit=not at.empty
            z=(at if hit else r).iloc[0 if hit else -1]
            threshold.append(dict(kind=k,seed=seed,task=key,reached=hit,step=z.step,distinct_programs=sizes[z.step],inputs=z.inputs,seconds=z.train_s,train_GF=z.train_GF))
    write('threshold70',threshold);write('chance',null)
    ood=x[x.task.str.endswith('_ood') & (x.task!='S3_ood')]
    agg=ood.groupby(['kind','seed','step'],as_index=False)[['inputs','train_s','train_GF','accuracy']].mean()
    write('macro',agg)
    for measure in ['inputs','train_s','train_GF']:
        common=agg.groupby(['kind','seed'])[measure].max().min()
        for (k,s),g in agg.groupby(['kind','seed']):
            for f in [.25,.5,1]:
                controls.append(dict(kind=k,seed=s,budget=measure,fraction=f,amount=f*common,
                    accuracy=np.interp(f*common,g[measure],g.accuracy)))
    write('matched',controls)
    end=x[x.step==cfg['steps']]
    stats=end.groupby(['task','kind']).accuracy.agg(['mean','std']).reset_index()
    write('task_stats',stats)
    print(stats.pivot(index='task',columns='kind',values='mean').round(1))
    print(pd.DataFrame(controls).query('fraction==1').groupby(['budget','kind']).accuracy.mean().unstack())
    fig,axes=plt.subplots(2,4,figsize=(14,7),layout='constrained',sharex=True,sharey=True)
    for ax,task in zip(axes.flat,families):
        for color,k in zip(colors,cfg['models']):
            d=x[(x.task==task+'_ood')&(x.kind==k)]
            for seed,g in d.groupby('seed'):
                ax.plot(g.inputs/1000,g.accuracy,color=color,alpha=.18,lw=.8)
            g=d.groupby('inputs').accuracy.mean()
            ax.plot(g.index/1000,g,color=color,lw=2,label=k)
        chance=np.mean([r['train_majority_on_dev'] for r in null if r['task']==task+'_ood'])
        ax.axhline(chance,color='gray',ls='--',lw=1)
        ax.set_title(task,loc='left',fontweight='bold')
        ax.grid(axis='y',alpha=.2);ax.spines[['top','right']].set_visible(False)
    axes[0,0].set_ylim(0,105)
    axes[0,0].legend(ncol=2,frameon=False,fontsize=8)
    fig.suptitle('Withheld programs   /   mean and individual seeds   /   dashed line predicts the training majority',fontsize=14)
    fig.supxlabel('Training inputs across all eight tasks (thousands)')
    fig.supylabel('Final answer accuracy (%)')
    fig.savefig(base/'mixed.png',dpi=125)
    return agg

def horizon():
    files=sorted((base/'horizon2').glob('*-N-*.csv'))
    h=pd.concat([pd.read_csv(p).assign(training=p.stem.split('-')[0],seed=int(p.stem.split('-')[2])) for p in files])
    write('horizon_means',h.drop(columns='seed').groupby(['training','length']).mean().reset_index())
    print('disagreements',h[['disagree32','disagree64']].max().to_dict())
    fig,axes=plt.subplots(1,3,figsize=(13,4),layout='constrained')
    for ax,metric,title in zip(axes,['final','angle_deg','max_block_retention'],['Final accuracy (%)','Angle to training centroid (degrees)','Strongest retained fraction']):
        for k,color in [('short',colors[2]),('terminal',colors[1])]:
            d=h[h.training==k];mult=100 if metric=='final' else 1
            for _,g in d.groupby('seed'):ax.plot(g.length,g[metric]*mult,lw=.8,alpha=.3,color=color)
            g=d.groupby('length')[metric].mean()
            ax.plot(g.index,g*mult,'o-',label='Prefix' if k=='short' else 'Terminal only',color=color,ms=4)
        ax.set_xscale('log',base=2);ax.set_xticks([4,16,64,256,1024],labels=[4,16,64,256,1024])
        ax.set_title(title,loc='left',fontsize=11,fontweight='bold')
        ax.grid(axis='y',alpha=.2);ax.spines[['top','right']].set_visible(False)
    axes[0].axhline(100/6,color='gray',ls='--',lw=1);axes[0].legend(frameon=False)
    fig.supxlabel('Number of operations')
    fig.savefig(base/'horizon.png',dpi=125)

if __name__=='__main__':
    if len(sys.argv)>2:base=Path(sys.argv[2])
    df,r=collect(['pilot','mixed']+(['language'] if 'lm' in sys.argv else []))
    analyze(df);horizon()
    if 'lm' in sys.argv:
        print(df.query("group=='language' and step==120").groupby(['kind','task']).nll.mean().unstack())
        print(r.groupby('group')[['inputs','targets','train_GF','train_s','total_s']].sum())
