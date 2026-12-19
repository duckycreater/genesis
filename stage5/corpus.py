"""Fetch development additions as inert UTF-8 only. Never read frozen examples."""
import json, re, time
from pathlib import Path
from data import cache,fetch,sha,Tokenizer,np
manifest=json.loads(Path('DATA_MANIFEST.json').read_text())
dest=Path(__file__).with_name('sources.json')
def read():
    assert sha((cache/'bpe.json').read_bytes())==manifest['tokenizer']
    tok=Tokenizer.from_file(str(cache/'bpe.json'))
    records=[{k:r[k] for k in ('domain','url','group','split','license','notice')} for r in manifest['records'] if r['split']!='test']
    for b in ('98','1661'):
        records.append(dict(domain='text',group=b,split='dev',license='US public domain text',notice=None,
            url=f'https://www.gutenberg.org/cache/epub/{b}/pg{b}.txt'))
    for name,repo,file,license in [('requests','psf/requests/v2.32.3','src/requests/models.py','Apache-2.0'),
                                   ('attrs','python-attrs/attrs/23.2.0','src/attr/_make.py','MIT')]:
        url='https://raw.githubusercontent.com/'+repo+'/'
        notice=fetch(url+'LICENSE')
        assert ('Apache License' if name=='requests' else 'Permission is hereby granted') in notice.decode()
        records.append(dict(domain='code',group=name,split='dev',license=license,notice=[url+'LICENSE',sha(notice)],url=url+file))
    data={};train=set()
    for i,r in enumerate(records):
        raw=fetch(r['url'])
        s=raw.decode('utf-8-sig').replace('\r\n','\n')
        if r['domain']=='text':
            s=re.split(r'(?im)^\*\*\* (?:START|END) OF .*?\*\*\*.*?$',s)[1]
            assert 'project gutenberg' not in s.lower()
        assert not re.search(r'BEGIN .*PRIVATE KEY',s)
        ids=np.array([1,*tok.encode(s).ids,2],dtype=np.int64)
        r.update(source_sha=sha(raw),id_sha=sha(ids.tobytes()),tokens=len(ids))
        if i<4:assert r['id_sha']==manifest['records'][i]['id_sha']
        words=s.lower().split()
        grams=set(zip(*(words[j:] for j in range(16))))
        if r['split']=='train':train.update(grams)
        else:
            r['train_overlap16']=len(grams & train)
            assert not r['train_overlap16'],r['group']
            data[r['domain']+'_'+r['group']]=(s,ids)
    if dest.exists():assert json.loads(dest.read_text())==records
    else:dest.write_text(json.dumps(records,indent=2))
    return data
if __name__=='__main__':
    t=time.perf_counter()
    try:print(list(read()))
    finally:print(time.perf_counter()-t)
