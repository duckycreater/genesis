"""Fetch data as text only. Freeze before fitting models. No external tokenizer."""
from pathlib import Path
import hashlib, json, re, time, urllib.request
import numpy as np
from tokenizers import Tokenizer, models, trainers, pre_tokenizers, decoders

cache=Path('cache')
def sha(b):return hashlib.sha256(b).hexdigest()
def fetch(url):
    p=cache/sha(url.encode())
    if not p.exists():
        with urllib.request.urlopen(url,timeout=25) as r:
            data=r.read()
        p.write_bytes(data)
    return p.read_bytes()

def prepare():
    cache.mkdir(exist_ok=True)
    records=[]; texts=[]
    for split,book,repo,ver,module,license_file in [
        ('train',1342,'click','8.1.7','core','LICENSE.rst'),
        ('dev',84,'flask','3.0.3','app','LICENSE.txt'),
        ('test',11,'jinja','3.1.4','environment','LICENSE.txt')]:
        base=f'https://raw.githubusercontent.com/pallets/{repo}/{ver}/'
        notice=fetch(base+license_file)
        assert b'Redistribution and use' in notice
        (cache/(repo+'.LICENSE')).write_bytes(notice)
        for domain,url,group in [('text',f'https://www.gutenberg.org/cache/epub/{book}/pg{book}.txt',str(book)),('code',base+f'src/{repo if repo!="jinja" else "jinja2"}/{module}.py',repo)]:
            raw=fetch(url)
            s=raw.decode('utf-8-sig').replace('\r\n','\n')
            if domain=='text':
                s=re.split(r'(?im)^\*\*\* (?:START|END) OF .*?\*\*\*.*?$',s)[1]
                assert 'project gutenberg' not in s.lower()
            else:
                assert not re.search(r'BEGIN .*PRIVATE KEY|[\w.-]+@[\w.-]+\.\w+',s)
            records.append(dict(group=group,split=split,domain=domain,url=url,source_sha=sha(raw),raw_bytes=len(raw),bytes=len(s.encode()),processed_sha=sha(s.encode()),license='Public domain US, historic English text only' if domain=='text' else 'BSD-3-Clause',notice=None if domain=='text' else [base+license_file,sha(notice)]))
            texts.append(s)
    # Exact normalized 16-word shingles, reject cross-split overlap.
    seen=set()
    for s in texts:
        words=s.lower().split()
        shingles=set(zip(*(words[i:] for i in range(16))))
        assert not shingles & seen
        seen.update(shingles)
    tok=Tokenizer(models.BPE(unk_token='<unk>'))
    tok.pre_tokenizer=pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder=decoders.ByteLevel()
    tok.train_from_iterator(texts[:2],trainers.BpeTrainer(vocab_size=8192,special_tokens=['<pad>','<bos>','<eos>','<unk>'],initial_alphabet=pre_tokenizers.ByteLevel.alphabet()))
    assert tok.get_vocab_size()==8192
    for s in ['Hello\n  print(3)','Tiếng Việt ∀x ∈ ℝ']:
        assert tok.decode(tok.encode(s).ids)==s
    tok.save(str(cache/'bpe.json'))
    for rec,s in zip(records,texts):
        ids=np.array([1,*tok.encode(s).ids,2],dtype=np.int64)
        rec.update(tokens=len(ids),distinct=len(set(ids)),id_sha=sha(ids.tobytes()))
        np.save(cache/(rec['split']+rec['domain']+'.npy'),ids)
    manifest=dict(preprocess=sha(Path(__file__).read_bytes()),tokenizer=sha((cache/'bpe.json').read_bytes()),records=records)
    p=Path('DATA_MANIFEST.json')
    if p.exists():assert json.loads(p.read_text())==manifest,'drift from frozen data'
    else:p.write_text(json.dumps(manifest,indent=2))
    print([(r['group'],r['tokens']) for r in records])
if __name__=='__main__':
    start=time.perf_counter()
    try:prepare()
    finally:print('seconds',time.perf_counter()-start)
