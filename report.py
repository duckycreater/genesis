"""Derive evidence tables and curves from raw logs. No test-set scores."""
import csv,datetime,json,hashlib
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
from collections import defaultdict

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def load(path):return json.loads(path.read_text())
def ledger(rows,name):
    Path(name+'.jsonl').write_text(''.join(json.dumps(row)+'\n' for row in rows))

def matmul(r):
    # Dominant train products, actual shape counts. Excludes non-matrix costs.
    c=r['config']; k=r['kind']; d=c['d']; T=c['context']; n=c['steps']*c['batch']
    base={'B01':4,'A':3,'S':3,'R':3,'N':4.25}[k]
    projection=(9+base)*d**2*T
    if k=='B01':mix=2*d*T*(T+1)/2
    else:
        b={'A':1,'S':1,'R':2,'N':4}[k]
        nodes=sum(T-2**j for j in range(int(np.log2(T))))
        mix=d*((b*b+b)*nodes+T*b+(16*T if k=='N' else 0))
    return int(6*n*(c['depth']*(projection+mix)+d*c['vocab']*(1 if r['task'] in ('state','terminal') else T)))

def energy(folder):
    with (folder/'power.csv').open() as f:
        rows=list(csv.reader(f))[1:]
    t=np.array([datetime.datetime.strptime(r[0],'%Y/%m/%d %H:%M:%S.%f').timestamp() for r in rows])
    w=np.array([float(r[1]) for r in rows])
    return dict(folder=str(folder),telemetry_s=t[-1]-t[0],gpu_j=float(np.trapz(w,t)),max_W=w.max(),
                mean_util_pct=np.mean([float(r[2]) for r in rows]),max_C=max(int(r[3]) for r in rows),power_sha=sha(folder/'power.csv'))

def main():
    records=[]; resources=[]; groups=defaultdict(list)
    root=Path('results')
    for folder in ['smoke','state','short','controls']:
        where=root/folder
        meter=energy(where)
        print(meter)
        resources.append(meter)
        for p in sorted(where.glob('*.json')):
            r=load(p)
            info={k:v for k,v in r.items() if k not in ('curves','steps','trace')}
            info.update(raw=p.as_posix(),sha=sha(p))
            if r['status']=='complete':
                assert sha(p.with_suffix('.pt'))==r['checkpoint']
                assert len(r['steps'])==r['config']['steps']
                info.update(approx_train_product_flop=matmul(r),final=r['curves'][-1])
                groups[r['task'],r['kind']].append(r)
            records.append(info)
    ledger(records,'EXPERIMENT_REGISTRY')
    ledger(resources,'GPU_LEDGER')
    print('wall s',sum(r['wall_s'] for r in records),'product FLOP',sum(r.get('approx_train_product_flop',0) for r in records))
    kinds=['B01','A','S','R','N']
    fig,ax=plt.subplots(2,2,figsize=(11,7),layout='constrained')
    colors=['#223451','#d25d2b','#00866f','#7e5fbd','#bc3578']
    headers=['task','model','seed','params','input','target','train_s','wall_s','steady_inputs_s','train_ms50','train_ms95','prefill_ms50','decode_ms50','decode_ms95','peak_MiB','train_product_GFLOP','dev']
    with (root/'metrics.csv').open('w',newline='') as f:
        w=csv.writer(f); w.writerow(headers)
        for task in ['lm','state','short','terminal','extended']:
            available=[k for k in kinds if (task,k) in groups]
            for kind,color in zip(kinds,colors):
                if kind not in available:continue
                runs=groups[task,kind]
                assert len(runs)==(1 if task=='lm' else 3)
                assert [r['data'] for r in runs]==[r['data'] for r in groups[task,available[0]]]
                for r in runs:
                    row=r['curves'][-1]
                    times=1000*np.array(r['steps'])[20:,3]
                    w.writerow([task,kind,r['seed'],r['params'],row['inputs'],row['targets'],row['train_s'],r['wall_s'],r['steady_inputs_s'],*np.percentile(times,[50,95]),r['prefill_ms'][0],*r['step_ms'],r['peak_alloc']/2**20,matmul(r)/1e9,json.dumps(row['dev'])])
                dev=list(row['dev'])
                final=np.array([[r['curves'][-1]['dev'][k][int(task!='lm')] for k in dev] for r in runs])
                if task!='lm':final*=100
                print(task,kind,'mean',final.mean(0).round(4),'sd',final.std(0,ddof=int(len(runs)>1)).round(3),'train s',round(np.mean([r['curves'][-1]['train_s'] for r in runs]),2))
                if task in ('terminal','extended'):continue
                panels=[(ax[0,0],'text'),(ax[0,1],'code')] if task=='lm' else [(ax[1,0],'16')] if task=='state' else [(ax[1,1],'4')]
                for chart,k in panels:
                    x=[v['targets']/1000 for v in runs[0]['curves']]
                    ys=np.array([[v['dev'][k][int(task!='lm')] for v in r['curves']] for r in runs])
                    if task!='lm':
                        ys*=100
                        for y in ys:chart.plot(x,y,color=color,lw=.7,alpha=.35)
                    chart.plot(x,ys.mean(0),label=kind,color=color,marker='o',ms=4,lw=1.8)
    for a,title in zip(ax.flat,['English development loss','Code development loss','S3 • train 8, score 16','S3 • supervise prefixes, score 4']):
        a.set_title(title,loc='left',fontweight='bold')
        a.set_xlabel('Training targets (thousands)')
        a.spines[['top','right']].set_visible(False)
        a.grid(axis='y',alpha=.23)
    for a in ax[0]:a.set_ylabel('Nats per token')
    for a in ax[1]:
        a.set_ylabel('Final state accuracy (%)')
        a.axhline(100/6,color='gray',ls='--',lw=1)
    ax[0,0].legend(ncols=3,frameon=False,fontsize=9)
    fig.suptitle('Development curves   /   LM uses one seed, S3 shows three seeds and their mean',fontsize=13)
    fig.savefig(root/'curves.png',dpi=140)
    with (root/'stress/stress.csv').open() as f:records=list(csv.DictReader(f))
    with (root/'stress_metrics.csv').open('w',newline='') as f:
        w=csv.writer(f)
        w.writerow(['model','length','seed19','seed43','seed71','mean','sample_sd','both_changed','both_insertion'])
        for k in kinds:
            for n in [8,16,32,128,256]:
                rows=[r for r in records if r['model']==k and int(r['length'])==n]
                assert [int(r['seed']) for r in rows[::384]]==[19,43,71]
                y,b,p,q,u=np.array([[int(r[j]) for j in ['truth','changed_truth','original','changed','insertion']] for r in rows]).T
                rates=100*(p==y).reshape(3,-1).mean(1)
                w.writerow([k,n,*rates,rates.mean(),rates.std(ddof=1),100*((p==y)&(q==b)).mean(),100*((p==y)&(u==y)).mean()])


if __name__=='__main__':main()
