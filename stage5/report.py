"""Reconstruct neural registry, CPU replay, matched budgets and diagnostic figures."""
from .fit import *
from stage4.transfer import load,digest
from stage4.study import products
from stage3.report import energy
from .paths import episodes
import pandas as pd
from matplotlib import pyplot as plt

@torch.no_grad()
def replay(base):
    runs=[];curves=[];checks=[];meters=[]
    sources=read()
    for tag in ('language','neural','text'):
        folder=base/tag
        m=json.loads((folder/'run.json').read_text())
        assert m['exit']==0
        meters.append({**energy(folder),**m})
        for file in sorted(folder.glob('*-???.json')):
            model,r=load(file);c=r['config'];seed=r['seed'];last=tag=='neural'
            a,dev=episodes(c,seed) if last else language(c,seed,sources)
            assert fingerprint(a,dev)==r['data_sha']
            assert r['status']=='complete' and len(r['steps'])==c['steps']
            assert np.isfinite(r['steps']).all()
            assert products(model,c,r['kind'],last)==r['flop_per_update']
            assert sum(p.numel() for p in model.parameters())==r['params']
            key=dict(group=tag,kind=r['kind'],seed=seed)
            for name,(x,y) in dev.items():
                logits=torch.cat([model(z,last=last)[0] for z in torch.tensor(x).split(16)])
                loss=torch.nn.functional.cross_entropy(logits.flatten(0,1),torch.tensor(y).flatten()).item()
                acc=(logits.argmax(-1)==torch.tensor(y)).double().mean().item()
                u,v=r['curves'][-1]['dev'][name]
                checks.append(dict(**key,task=name,loss_gap=abs(loss-u),acc_gap=abs(acc-v)))
                assert abs(loss-u)<1e-4 and abs(acc-v)<1e-6
            for z in r['curves']:
                for name,(loss,acc) in z['dev'].items():
                    curves.append(dict(**key,task=name,step=z['step'],accuracy=acc,nll=loss,train_s=z['train_s'],
                        elapsed_s=z['elapsed_s'],GF=z['step']*r['flop_per_update']/1e9,inputs=z['step']*c['batch']*c['context']))
            steps=c['steps'];n=steps*c['batch']*c['context'];dt=r['curves'][-1]['train_s']
            runs.append(dict(**key,path=file.as_posix(),sha=digest(file),weights_sha=r['weights_sha'],revision=r['revision'],
                params=r['params'],param_bytes=r['weights_bytes'],peak=r['peak_bytes'],state=r['cache_bytes'],steps=steps,
                inputs=n,targets=n if not last else n//c['context'],train_s=dt,inputs_s=n/dt,wall_s=r['wall_s'],
                prefill_ms=r['prefill_ms'][0],decode_ms=r['decode_ms'][0],GF=r['flop_per_update']*steps/1e9))
    assert len(runs)==15 and len(checks)==135
    return {k:pd.DataFrame(v) for k,v in dict(runs=runs,curves=curves,replay=checks,meters=meters).items()}

def matched(curves):
    out=[]
    for g,x in curves.groupby('group'):
        for k in ['inputs','GF','train_s','elapsed_s']:
            end=x.groupby(['seed','kind'])[k].max().min()
            for (seed,kind,task),v in x.groupby(['seed','kind','task']):
                assert v[k].is_monotonic_increasing and v[k].min()<=end<=v[k].max()
                out.append(dict(group=g,seed=seed,kind=kind,task=task,budget=k,amount=end,
                    accuracy=np.interp(end,v[k],v.accuracy),nll=np.interp(end,v[k],v.nll)))
    return pd.DataFrame(out)
def plot(base,root):
    fig,axes=plt.subplots(2,3,figsize=(14,7.6),layout='constrained')
    for ax,(file,task,kinds,label,target,title) in zip(axes.flat,[
        ('paths/paths','three',['finite','beam','refine'],'n','accuracy','Three-step paths'),
        ('challenge/parts','right',['scratch','parts'],'n','acc','Related branch'),
        ('challenge/parts','reverse',['scratch','parts'],'n','acc','Reversed coordinates'),
        ('reuse/curves','unfamiliar',['direct','whole','adaptive'],'uses','us','Shared prefix, new endings'),
        ('belief/curve','switch',['fixed','refine','continuous'],'step','acc','Rule changes after 48'),
        ('economy/curve','inverted',['scratch','refine','reptile','finetune'],'n','acc','Inverted rule')]):
        a=pd.read_csv(base/(file+'.csv'))
        for j,k in enumerate(kinds):
            v=a[(a.task==task)&(a.method==k)].groupby(label)[target]
            y=v.median() if target=='us' else v.mean()
            ax.plot(y.index,y,label=k,color=['#37445D','#027565','#c64d34','#977026'][j],lw=2.1,ls=['-','-','--',':'][j])
        if task=='switch':ax.axvline(48,color='gray',lw=1,ls=':')
        ax.set_title(title,loc='left',weight='bold')
        ax.set_xlabel(dict(n='Support examples',uses='Batches',step='Observation')[label])
        ax.set_ylabel('Cumulative microseconds' if target=='us' else 'Accuracy')
        if target!='us':ax.set_ylim(-.05,1.06)
        ax.legend(frameon=False,fontsize=8);ax.spines[['right','top']].set_visible(False)
    fig.suptitle('Stage 5 development results   /   mean accuracy and median CPU cost',fontsize=16)
    fig.savefig(root/'summary.png',dpi=120)
if __name__=='__main__':
    tick=time.perf_counter();root=Path(sys.argv[1]);root.mkdir(parents=True);torch.set_num_threads(3)
    frames=replay(root.parent)
    frames['matched']=matched(frames['curves'])
    for k,d in frames.items():d.to_csv(root/(k+'.csv'),index=False)
    plot(root.parent,root)
    (root/'meta.json').write_text(json.dumps(dict(seconds=time.perf_counter()-tick,revision=git())))
