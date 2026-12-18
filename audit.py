"""Cross-check the reconstruction using the source table cells, with no refitting."""
import hashlib, csv, json, sys, zipfile, xml.etree.ElementTree as ET, time
from pathlib import Path
from statistics import mean,stdev
import numpy as np

def main(doc):
    start=time.perf_counter()
    assert hashlib.sha256(doc.read_bytes()).hexdigest()=='8de3d0453c4dc82d2e2a5728c80064323b41fed4465d01a15f50669bdd615483'
    with zipfile.ZipFile(doc) as z:
        root=ET.fromstring(z.read('word/document.xml'))
    lines=['']+[''.join(p.itertext()) for p in root.iter('{http://schemas.openxmlformats.org/wordprocessingml/2006/main}p')]
    results=Path('results/stream')
    d=json.loads((results/'summary.json').read_text())
    for name,sha in d['hashes'].items():assert hashlib.sha256((results/name).read_bytes()).hexdigest()==sha
    raw=list(csv.DictReader((results/'d2.csv').open()))
    assert len(raw)==1800
    audit=[]
    def check(section,method,i,observed,places):
        expected=float(lines[i].replace(',','.'))
        audit.append([section,method,i,expected,observed,round(float(observed),places)==expected])
    for sec,mode,startrow in [(67,'random',969),(68,'near',1013),(69,'rewrite',1057)]:
        for j in range(6):
            i=startrow+5*j
            vals=[r for r in raw if r['mode']==mode and r['n']==lines[i]]
            assert len(vals)==100
            for a,key in enumerate(['add','delta','fifo128']):
                check(sec,mode+lines[i],i+1+a,mean(float(r[key]) for r in vals),2)
            check(sec,mode+lines[i],i+4,stdev(float(r['delta']) for r in vals),2)
    for i in range(1439,1511,6):
        key=lines[i]
        row=d[key]
        for j in range(2):
            check(96,key,i+2+j,100*row[j][0],1)
            check(96,key,i+4+j,row[j][3],3)
    for i in range(1524,1554,5):
        key=lines[i]
        row=d['selector'][key]
        for j,k in enumerate([0,1,3,2]):check(97,key,i+1+j,row[k]*(100 if not k else 1),5)
    for i,key in enumerate(['0','1','2','3','exact']):
        row=d[key]; a,b,_,w=row['mean']
        for j,(v,nd) in enumerate([(100*a,2),(b,4),(w,2),(row['peak'],0)]):check(98,key,1569+6*i+j,v,nd)
        if i:
            for j,k in enumerate(['wins','losses','worse']):check(99,key,1613+5*(i-1)+j,row[k],0)
    for i,key in enumerate(['m6','m8','m11','m16']):
        a,b,e,w=d[key]['mean']
        for j,(v,nd) in enumerate([(w,0),(100*a,2),(b,5),(e,5)]):check(100,key,1647+6*i+j,v,nd)
    with Path('results/audit.csv').open('w',newline='') as f:
        writer=csv.writer(f);writer.writerow(['section','method','paragraph','reported','observed','match'])
        writer.writerows(audit)
    for s in sorted(set(a[0] for a in audit)):
        rows=[r for r in audit if r[0]==s]
        print(s,sum(r[-1] for r in rows),'of',len(rows))
    print('time',time.perf_counter()-start)

if __name__=='__main__':main(Path(sys.argv[1]))
