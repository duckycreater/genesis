"""Offline checks for the recorded Stage 2 execution. Requires local checkpoints."""
import json
from pathlib import Path
from train import torch,sha,digest,lm_data
from .tasks import build
from .study import products
from .candidates import make
from .dictionary import exact
import numpy as np
import pandas as pd

root=Path('results/s2')
def read(name):return pd.read_csv(root/(name+'.csv'))

def verify():
    torch.set_num_threads(2)
    runs=read('runs')
    assert len(runs)==32 and not runs.duplicated(['group','kind','seed']).any()
    for (group,seed),rows in runs.groupby(['group','seed']):
        mixed=group!='language'
        if mixed:
            pair,dev,fp=build(seed,64 if group=='pilot' else 512)
            seen=set(map(bytes,pair[0].reshape(-1,10)))
            for x,_ in dev.values():
                assert not seen.intersection(map(bytes,x))
                seen.update(map(bytes,x))
        else:
            pair,dev=lm_data(json.loads(Path(rows.iloc[0].path).read_text())['config'],seed)
            fp=sha(b''.join(z.tobytes() for xy in [pair,*dev.values()] for z in xy))
            assert not set(map(bytes,pair[0])).intersection(bytes(row) for x,_ in dev.values() for row in x)
        for row in rows.itertuples():
            p=Path(row.path)
            d=json.loads(p.read_text())
            c=d['config']
            assert digest(p)==row.sha and d['status']=='complete'
            assert fp==d['data_sha']==row.data
            assert len(d['steps'])==c['steps']
            assert [v['step'] for v in d['curves']]==c['checkpoints']
            assert np.isfinite(d['steps']).all()
            ck=p.with_suffix('.pt')
            assert digest(ck)==d['checkpoint']==row.checkpoint
            state=torch.load(ck,map_location='cpu',weights_only=True)
            assert state['meta']['step']==c['steps'] and state['meta']['data_sha']==fp
            model=make(row.kind,c['d'],c['depth'],c['vocab'],mixed)
            model.load_state_dict(state['model'])
            assert len(state['opt']['state'])==len(list(model.parameters()))
            assert all(int(v['step'])==c['steps'] for v in state['opt']['state'].values())
            assert sum(p.numel() for p in model.parameters())==row.params==d['params']
            assert products(model,c,row.kind,mixed)==d['flop_per_update']
    for row in read('telemetry').itertuples():
        assert digest(Path(row.folder)/'power.csv')==row.power_sha
    print('32 trials, complete schedules, separated datasets, model, optimizer, work and power hashes OK')
    from .tasks import families
    for group in ['table-pilot','tables']:
        records=read(group+'/curves')
        with np.load(root/group/'weights.npz') as weights:
            assert len(weights)==len(records)
            for row in records.itertuples():
                k=families.index(row.task)
                a=weights[f'{k}_{row.seed}_{row.n}_{row.method}']
                ok=a.argmax(-1)==exact(k)
                assert ok.all()==row.certified and np.isclose(ok.mean(),row.cell_accuracy)
                if row.certified:assert row.hard8==row.hard128==row.hard1024==1
    print('154 dictionary fits checked against analytical operators')
    for p in (root/'horizon2').glob('*.npz'):
        with np.load(p) as obj:
            v=obj['values']
            assert v.shape==(192,9,14)
            assert np.allclose(v.mean(0),pd.read_csv(p.with_suffix('.csv')).values[:,1:15],atol=1e-6)
    e=read('extract/extraction')
    for row in e.itertuples():
        m=np.array(json.loads(row.inferred))
        truth=exact(0).T
        assert int((m==truth).sum())==row.correct_cells
        if row.correct_cells==36:assert row.composition==216 and row.inverse==36 and row.identity==6
    a=read('consolidate/controls')
    b=read('consolidate/snap')
    assert len(a)==486 and len(b)==108
    assert (a[a.method=='pred'].set_index('model').correct_cells==e[e.model.str.contains('-N-')].set_index('model').correct_cells).all()
    print('Horizon arrays, finite actions and extraction controls OK')

if __name__=='__main__':
    import sys
    if len(sys.argv)>1:root=Path(sys.argv[1])
    verify()
