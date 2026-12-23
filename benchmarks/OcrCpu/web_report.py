"""Recompute the eight-client end-to-end comparison from individual responses."""
import json,random,csv,statistics as st
from run import A,B
from acceptance import read,write,quantile
from audit_runs import lines
from data.score import load,score
H=A/'http'
rows=[]
pages=load(A/'data/pages.jsonl','test')
base=load(A/'results/page-base-w4t1b1-r0/rows.jsonl')
for key,folder in [('stock','primary'),('native','final-v4'),('ship','ship-v4'),('ort','final-ort-clean'),('ov','final-ov-clean'),('mix','ship-mix'),('detect','final-web')]:
    records=[]
    for r in range(3):
        name={'stock':'v4-old','ship':'v4-new','mix':'mix-new'}.get(key,key)
        d=H/folder/(name+f'-c8-r{r}')
        s=read(d/'summary.json')
        items=list(lines(d/'requests.jsonl'))
        requested=list(pages)
        random.Random(20261222+r).shuffle(requested)
        assert [x['id'] for x in items]==requested and all(x['sha256']==pages[x['id']]['sha256'] for x in items)
        assert s['success']==len(items)==100 and all(x['status']==200 for x in items)
        assert sum(x['boxes'] for x in items)==2953
        v=dict(engine=key,round=r,n=len(items),rate=s['throughput'],seconds=s['wallSec'],cpuMs=s['cpuMs'],
               cores=s['cpuSec']/s['wallSec'],peakMiB=s['rss']/2**20,alloc=s.get('allocated',''),
               ready=s['readySec'],first=s['firstMs'])
        for field in ('ms','queueMs'):
            times=[x[field] for x in items]
            for q in (50,95,99):
                v[field+str(q)]=st.median(times) if q==50 else quantile(times,q/100)
        for k in ('scoreDelta','confidenceDelta','textChanged','meanMatchedIoU'):v[k]=''
        if key not in ('mix','detect'):
            grade,_=score(pages,{x['id']:x for x in items},'page',base)
            c=grade['comparison']
            assert c['meanMatchedIoU']==1 and c['textChanged']==c['reordered']==c['unmatched']==c['countChanged']==0
            for k in ('scoreDelta','confidenceDelta','textChanged','meanMatchedIoU'):v[k]=c[k]
        rows.append(v)
        records.append(v)
    print(key,*(round(st.median(x[k] for x in records),3) for k in
          ('rate','ms50','ms95','ms99','queueMs95','cpuMs','cores','peakMiB')))
write(B/'http/compared.csv', rows)

