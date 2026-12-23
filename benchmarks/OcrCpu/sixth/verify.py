"""Validate IDs, split boundaries, hashes, repeated predictions and paired accuracy independently."""
import hashlib
from bench import sets,ROOT,read,ENGINES,A,R,M,D,J
from report import signature,rect,save

def digest(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()

def verify():
    inventory=[]
    checks=[]
    hashes=[]
    for p in (M/'det.onnx',M/'v4.gguf',D/'rec-static.onnx',D/'ctc-characters.json',
              A/'f5addr/Runner.dll',A/'f5addr-net/Runner.dll',R/'host/Host.dll',
              J/'rec.pt',J/'det.pt',ROOT/'bridge/bin/Host.dll',ROOT/'bridge/bin/ocr_torch.dll',
              ROOT/'rctw/gt.zip',ROOT/'total/samples.json'):
        hashes.append(dict(file='/'.join(p.parts[-2:]),sha256=digest(p)))
    for d in sets:
        base=ROOT/d
        for stem in ['pages','lines','http']+(['labeled'] if d=='rctw' else []):
            path=base/(stem+'.jsonl')
            hashes.append(dict(file=d+'/'+path.name,sha256=digest(path)))
            rows=read(path)
            assert len({x['id'] for x in rows})==len(rows)
            assert not {x['sha256'] for x in rows if x['split']=='warm'} & {x['sha256'] for x in rows if x['split']=='test'}
            for x in rows:
                assert digest(base/x['path'])==x['sha256']
                inventory.append(dict(dataset=d,manifest=stem,split=x['split'],id=x['id'],width=x['width'],height=x['height'],
                                      sha256=x['sha256'],upstream_sha256=x.get('source_sha256','')))
        for task in ['crop','page']+(['labeled'] if d=='rctw' else []):
            source='lines' if task=='crop' else 'pages' if task=='page' else 'labeled'
            ids={x['id'] for x in read(base/(source+'.jsonl')) if x['split']=='test'}
            first={}
            for r in range(1 if task=='labeled' else 3):
                for e in ENGINES:
                    rows=read(base/'runs'/f'{task}-{e}-{r}'/'rows.jsonl')
                    group={x['id']:x for x in rows}
                    assert len(group)==len(rows) and set(group)==ids
                    if not r:first[e]=group
                    assert all(signature(first[e][i])==signature(group[i]) for i in ids)
                    a=first['maomi']
                    coords=changed=0
                    conf=0.
                    boxes=0
                    for i in ids:
                        x,y=a[i],group[i]
                        if task=='crop':
                            assert x['ids']==y['ids'] and x['text']==y['text']
                            conf=max(conf,abs(x['confidence']-y['confidence']))
                        else:
                            boxes+=len(x['boxes'])
                            for u,v in zip(x['boxes'],y['boxes'],strict=True):
                                coords+=int(rect(u)!=rect(v))
                                changed+=int(u['text']!=v['text'])
                                conf=max(conf,abs(u['confidence']-v['confidence']))
                    checks.append(dict(dataset=d,task=task,engine=e,round=r,items=len(group),boxes=boxes,
                        changed_coordinates=coords,changed_strings=changed,max_confidence_delta=conf))
    save('verification',checks)
    save('inventory',inventory)
    save('hashes',hashes)
    print('Checked',len(checks),'runs,',len(inventory),'manifest records')
if __name__=='__main__':verify()
