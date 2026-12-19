from pathlib import Path
from time import perf_counter as clock
import json,sys,hashlib,subprocess
import pandas as pd
import numpy as np
from threadpoolctl import threadpool_limits
from stage5.challenge import subgraphs,prior

def main(root):
    t=clock();root.mkdir(parents=True)
    def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
    run=pd.read_csv('results/s5/report/runs.csv')
    for v in run.itertuples():
        p=Path(v.path)
        assert v.sha==sha(p) and v.weights_sha==sha(p.with_suffix('.npz'))
    records={}
    for tag,fn in [('parts',lambda:subgraphs(Path('results/s5/challenge'))),('prior',prior)]:
        original=Path('results/s5/challenge')/(tag+'.csv')
        a=pd.read_csv(original);b=pd.DataFrame(fn())
        for key in a.columns:
            if key.endswith(('_ms','_ns')):continue
            pd.testing.assert_series_equal(a[key],b[key])
        records[tag]=dict(rows=len(a),hash=sha(original))
        a.groupby(['task']+(['method'] if tag=='parts' else [])+['n']).acc.agg(['mean','size']).to_csv(root/(tag+'.csv'))
    docs=subprocess.check_output(['git','ls-files','*.md','*.jsonl','*.yaml','stage*/panel.json','prior_art.csv','protocol.json']).decode().splitlines()
    records['sources']={p:sha(Path(p)) for p in docs if not p.startswith('stage6/')}
    records['spec']=sha(Path('E:/AI_Flagship_Genesis_v4.0.docx'))
    assert records['spec'] in Path('REQUIREMENTS.yaml').read_text()
    records['seconds']=clock()-t
    print(len(run),records['parts'],records['prior'])
    (root/'meta.json').write_text(json.dumps(records,indent=2))
if __name__=='__main__':
    with threadpool_limits(1):main(Path(sys.argv[1]))
