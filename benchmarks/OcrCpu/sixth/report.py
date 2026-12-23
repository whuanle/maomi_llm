"""Read-only scoring. All public tables contain aggregates, no image bytes or transcriptions."""
from bench import ROOT,ENGINES,sets,read
from data.score import edits
from pathlib import Path
from statistics import median, mean
import csv, math, json, unicodedata, sys
from collections import Counter

OUT=Path(__file__).parent/'results'
OUT.mkdir(exist_ok=True)
def save(name,rows):
    with (OUT/(name+'.csv')).open('w',encoding='utf8',newline='') as file:
        writer=csv.DictWriter(file,fieldnames=list(rows[0]),lineterminator='\n')
        writer.writeheader()
        for x in rows:
            writer.writerow({k:round(v,6) if isinstance(v,float) else v for k,v in x.items()})

def numeric():
    import numpy as np
    out=[]
    for d in sets:
        for task in ['rec','det']:
            root=ROOT/d/'proof'
            ref=root/f'{task}-maomi-0'
            ids=[x['id'] for x in read(ref/'rows.jsonl')]
            for engine in ['ov','torch']:
                cand=root/f'{task}-{engine}-0'
                assert ids==[x['id'] for x in read(cand/'rows.jsonl')]
                count=delta=flips=0
                largest=0.
                for i in range(len(ids)):
                    a,b=[np.fromfile(f/'output'/f'{i:06d}.bin',np.float32) for f in (ref,cand)]
                    assert len(a)==len(b)==(265000 if task=='rec' else 409600)
                    diff=np.abs(a-b)
                    assert np.isfinite(diff).all()
                    count+=len(a)
                    delta+=float(diff.sum(dtype=np.float64))
                    largest=max(largest,float(diff.max()))
                    if task=='rec':
                        flips+=int((a.reshape(40,-1).argmax(1)!=b.reshape(40,-1).argmax(1)).sum())
                    else:flips+=int(((a>.2)!=(b>.2)).sum())
                out.append(dict(dataset=d,task=task,against=engine,n=len(ids),values=count,max_abs=f'{largest:.9g}',
                                mean_abs=f'{delta/count:.9g}',decisions_changed=flips))
    save('probabilities',out)
    for x in out:print(x)

def norm(s):return ''.join(unicodedata.normalize('NFKC',s).casefold().split())
def quality(truth,rows):
    totals=Counter()
    for x in rows:
        a=truth[x['id']]['text']
        b=x.get('text') or ''
        totals.update(chars=len(a),err=edits(a,b)[0],equal=int(a==b),normchars=len(norm(a)),
                      normerr=edits(norm(a),norm(b))[0],normequal=int(norm(a)==norm(b)),empty=int(not b))
    return dict(chars=totals['chars'],edits=totals['err'],cer=100*totals['err']/totals['chars'],
                exact=100*totals['equal']/len(rows),norm_cer=100*totals['normerr']/totals['normchars'],
                norm_exact=100*totals['normequal']/len(rows),empty=totals['empty'])

def area(b):return max(0,b[2]-b[0])*max(0,b[3]-b[1])
def overlap(a,b):return area((max(a[0],b[0]),max(a[1],b[1]),min(a[2],b[2]),min(a[3],b[3])))
def rect(b):return b['x'],b['y'],b['x']+b['width'],b['y']+b['height']
def detect(truth,rows):
    totals=Counter()
    for row in rows:
        page=truth[row['id']]
        if not page.get('annotation_available',True):continue
        gt=[b for b in page['boxes'] if not b.get('ignore')]
        ignore=[b['box'] for b in page['boxes'] if b.get('ignore')]
        boxes=row['boxes']
        totals.update(images=1,gt=len(gt),pred=len(boxes))
        pairs=[]
        for i,b in enumerate(boxes):
            r=rect(b)
            for j,item in enumerate(gt):
                target=item['box']
                inter=overlap(r,target)
                iou=inter/(area(r)+area(target)-inter)
                if iou>=.5:pairs.append((-iou,i,j))
        hits=set()
        matched=set()
        for _,i,j in sorted(pairs):
            if i in hits or j in matched: continue
            hits.add(i)
            matched.add(j)
            totals.update(tp=1,correct=int(boxes[i]['text']==gt[j]['text']))
        for i,b in enumerate(boxes):
            if i not in hits and any(overlap(rect(b),r)>=area(rect(b))*.5 for r in ignore):totals.update(excluded=1)
    p=totals['pred']-totals['excluded']
    n=totals['gt']
    t=totals['tp']
    return dict(images=totals['images'],gt=n,pred=p,excluded=totals['excluded'],matched=t,precision=100*t/p,
                recall=100*t/n,f1=200*t/(p+n),exact_spot_f1=200*totals['correct']/(p+n))

def signature(x):
    if x.get('boxes') is not None:return [(rect(b),b['text']) for b in x['boxes']]
    return x.get('text')

def stats(d,task,e,r,path):
    s=json.loads((path/'summary.json').read_bytes())
    rows=read(path/'rows.jsonl')
    assert s['count']==len(rows) and len(set(x['id'] for x in rows))==len(rows)
    assert s['success']==sum(x['error'] is None for x in rows)
    ms=sorted(x['ms'] for x in rows if x['error'] is None)
    assert s['success']==len(rows) or task=='http'
    result=dict(dataset=d,task=task,engine=e,round=r,n=len(rows),failed=len(rows)-len(ms),
        rate=s.get('rate',s.get('throughput')),p50=median(ms),p95=ms[math.ceil(len(ms)*.95)-1],p99=ms[math.ceil(len(ms)*.99)-1],
        cpu_ms=s.get('cpuMs',s.get('cpu_ms'))/len(ms),cores=s['cores'],peak_mib=s.get('peak',s.get('peak_rss'))/2**20,
        load_ms=s.get('loadMs',s.get('load_ms',s.get('load_with_import_ms'))),first_ms=s.get('firstMs',s.get('first_ms')))
    return rows,result

def report(partial=False):
    raw=[];matches=[];stages=[];accuracy=[];boxes=[];bydensity=[];http=[];tuning=[]
    for path in sorted((ROOT/'rctw/tune').glob('*')):
        task,e,_,shape=path.name.split('-')
        _,v=stats('rctw',task,e,shape,path)
        tuning.append(v)
    save('tuning',tuning)
    for d in sets:
        base=ROOT/d
        lines={x['id']:x for x in read(base/'lines.jsonl') if x['split']=='test'}
        for task in ['page','crop','rec','det','labeled','http']:
            if task=='labeled' and d!='rctw': continue
            names=['maomi','llama'] if task=='http' else ENGINES
            for r in range(1 if task in ['labeled','http'] else 3):
                ref=None
                for e in names:
                    path=base/'runs'/f'{task}-{e}-{r}'
                    if partial and not (path/'rows.jsonl').exists():continue
                    if partial and not (path/'summary.json').exists():continue
                    rows,v=stats(d,task,e,r,path)
                    raw.append(v)
                    key=dict(dataset=d,task=task,engine=e,round=r)
                    if ref is None:ref=rows
                    assert [x['id'] for x in rows]==[x['id'] for x in ref]
                    if task in ['page','labeled','crop','http']:
                        matches.append(dict(**key,n=len(rows),different_from_maomi=sum(signature(x)!=signature(y) for x,y in zip(ref,rows))))
                    if task in ['crop','http'] and r==0:
                        if task=='crop':assert set(lines)=={x['id'] for x in rows}
                        accuracy.append(dict(**key,n=len(rows),**quality(lines,rows)))
                    if task=='http':
                        s=json.loads((path/'summary.json').read_bytes())
                        http.append(dict(**v,**{k:s[k] for k in ['prompt_tokens','generated_tokens','cached_tokens','prompt_ms','generated_ms','truncated']}))
                    if task not in ('page','labeled'):continue
                    if r==0 and (task=='labeled' or d=='total'):
                        truth={x['id']:x for x in read(base/('pages.jsonl' if d=='total' else 'labeled.jsonl')) if x['split']=='test'}
                        assert set(truth)=={x['id'] for x in rows}
                        boxes.append(dict(**key,**detect(truth,rows)))
                    parts={k:mean(x[k] for x in rows) for k in ('readMs','decodeMs','detMs','cropMs','recMs','ms')}
                    stages.append(dict(**key,images=len(rows),boxes=sum(len(x['boxes']) for x in rows),**parts))
                    for lo,hi in [(0,2),(3,6),(7,12),(13,1000000)]:
                        sub=[x for x,y in zip(rows,ref) if lo<=len(y['boxes'])<=hi]
                        if sub:bydensity.append(dict(**key,min_boxes=lo,images=len(sub),mean_ms=mean(x['ms'] for x in sub)))
    for name,data in [('rounds',raw),('agreement',matches),('stages',stages),('quality',accuracy),('detection',boxes),('density',bydensity),('http',http)]:
        if data:save(name,data)
    final=[]
    for d,t,e in dict.fromkeys((x['dataset'],x['task'],x['engine']) for x in raw):
        records=[x for x in raw if (x['dataset'],x['task'],x['engine'])==(d,t,e)]
        v=dict(dataset=d,task=t,engine=e,rounds=len(records),n=records[0]['n'],failed=sum(x['failed'] for x in records))
        v.update({k:median(x[k] for x in records) for k in ('rate','p50','p95','p99','cpu_ms','cores','peak_mib')})
        v.update(low=min(x['rate'] for x in records),high=max(x['rate'] for x in records))
        final.append(v)
        print(d,t,e,v['rounds'],*[round(v[k],2) for k in ['rate','low','high','p95','cpu_ms']])
    save('median',final)
if __name__=='__main__':
    if 'numeric' in sys.argv:numeric()
    else:report('partial' in sys.argv)
