"""Post-hoc tokenizer check. Preserve original scoring, inspect literal digits independently."""
from .semantic import questions,read,clock,Path,sys,json,pd,rev
import re
def main(root):
    t=clock();root.mkdir(parents=True);rows=[]
    for task,i,prompt,y in questions(read()):
        for mode,pat in [('digits',r'[01]'),('literal',r'(?<!\d)[01](?!\d)')]:
            a=re.findall(pat,prompt)
            for k in ['count','recent']:
                if k=='count':p=(1+a.count('1'))/(2+len(a))
                else:p=.5 if not a else (.75 if a[-1]=='1' else .25)
                rows.append(dict(task=task,item=i,method=mode+'_'+k,correct=int((p>.5)==y),tie=p==.5,p1=p,y=y))
    pd.DataFrame(rows).to_csv(root/'audit.csv',index=False)
    (root/'meta.json').write_text(json.dumps(dict(seconds=(clock()-t)*1e-9,revision=rev())))
if __name__=='__main__':main(Path(sys.argv[1]))
