"""Prepare a private, hash-checked model directory and stable MLQA test inputs."""
import os, json, hashlib, shutil, sys, zipfile, urllib.request
from pathlib import Path
lab=Path(os.getenv("EMBED_LAB","G:/embed-lab"))
root=lab/"models"
out=Path("results")
source=Path(os.getenv("EMBED_SOURCE","G:/models/maomi-bench"))
mini=Path(os.getenv("EMBED_MINI","F:/workspace/maomi_llm/artifacts/models/embedding"))
def digest(p):
    with p.open('rb') as f: return hashlib.file_digest(f,"sha256").hexdigest()
def key(s):return hashlib.sha256(('1226:'+s).encode()).hexdigest()
def save(p,x):p.write_text(json.dumps(x,ensure_ascii=False,indent=1),encoding='utf8')
def weights():
    ms=[m for m in json.loads(Path('../../src/Maomi.LLM.Models/catalog.json').read_text(encoding='utf-8-sig')) if m['group']=='Embedding']
    for m in ms:
        folder=root/m['id']
        folder.mkdir(parents=True,exist_ok=True)
        origin=mini if m['id']=='minilm-l6-v2' else source/m['id']
        for f in m['files']:
            a=origin/f['path']
            b=folder/f['path']
            if not b.exists():
                b.parent.mkdir(parents=True,exist_ok=True)
                shutil.copyfile(a,b)
            assert digest(b)==f['sha256'],b
        print(m['id'],flush=True)
    for p in (source/'minilm-l6-v2').glob('*.gguf'):
        dest=root/'minilm-l6-v2'/p.name
        if not dest.exists():shutil.copyfile(p,dest)
        ms.append(dict(id=p.stem,entry=p.name,sha256=digest(dest)))
    save(out/'assets.json',ms)
def corpus():
    z=lab/'MLQA_V1.zip'
    if not z.exists():urllib.request.urlretrieve('https://dl.fbaipublicfiles.com/MLQA/MLQA_V1.zip',z)
    assert digest(z)=='246e8089933d13007fe80684d5c5c0713d6834cf8b3b4a0ec7c66f0a0d2baac8'
    archive=zipfile.ZipFile(z)
    site=json.loads(Path(os.getenv('EMBED_SITE','F:/workspace/maomi-docs/docs/zh/maomi_runtime/data/embedding-search-20261222.json')).read_text(encoding='utf-8-sig'))['scores']
    for d in ['en','zh']:
        def read(split,q):
            file=f'MLQA_V1/{split}/{split}-context-{d}-question-{q}.json'
            for page in json.loads(archive.read(file))['data']:
                for p in page['paragraphs']:
                    for qa in p['qas']:yield page['title'],p['context'],qa
        # One gold per SQuAD-style QA. Preserve all annotated paragraphs for repeated question texts.
        docs={};qs={};titles=set()
        for q in ['en','zh']:
            labels={}
            for t,c,a in read('test',q):
                labels.setdefault(a['question'],{})[key(c)]=(t,c,a)
            for s in sorted(labels,key=key)[:100]:
                matches=labels[s]
                qs[q+key(s)]=dict(text=s,role='q',lang=q,rel={k:1 for k in matches},source=[a['id'] for _,_,a in matches.values()])
                for k,(t,c,a) in matches.items():docs[k]=c;titles.add(t)
        others={key(c):(t,c) for t,c,a in read('test',d)}
        for k in sorted(others,key=lambda x:(others[x][0] not in titles,x)):
            if len(docs)>=1000:break
            t,c=others[k];docs[k]=c;titles.add(t)
        assert len(docs)==1000 and len(qs)==200
        data={k:dict(text=docs[k],role='d',lang=d) for k in sorted(docs)}|qs
        save(lab/f'qa-{d}.json',data)
        dev=list(read('dev',d))
        distinct={};pages={}
        for t,c,a in dev:
            if t not in titles:distinct[a['question']]=t;pages[c]=t
        texts=sorted(distinct,key=key)
        reserved={distinct[s] for s in texts[:12]}
        warm=[s for s in texts if distinct[s] in reserved][:10]
        test=[s for s in texts if distinct[s] not in reserved]
        passages=[s for s in sorted(pages,key=key) if pages[s] not in reserved]
        print(d,len(test),len(passages))
        for mode,rows,role in [('warm',warm,'q'),('query',test[:100],'q'),('doc',passages[:32],'d')]:
            save(lab/f'{mode}-{d}.json',{key(s):dict(text=s,role=role,lang=d) for s in rows})
    help={}
    for r in site:
        if r['模型']!=site[0]['模型']:break
        d,q=r['文档语言'],r['问题语言']
        help[d+r['候选ID']]=dict(text=r['原文'],role='d',lang=d)
        help.setdefault(q+key(r['问题']),dict(text=r['问题'],role='q',lang=q,rel={}))['rel'][d+r['预期ID']]=1
    assert len(help)==56
    save(lab/'help.json',help)
    save(out/'corpus.json',{p.name:dict(sha256=digest(p),count=len(json.loads(p.read_bytes()))) for p in lab.glob('*.json') if p.stem.split('-')[0] in ['qa','warm','query','doc','help']})
if __name__=='__main__':
    lab.mkdir(exist_ok=True)
    corpus()
    weights()
