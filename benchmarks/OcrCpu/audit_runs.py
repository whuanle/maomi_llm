"""Check full request identity, then export metrics without labels, predictions or paths."""
from pathlib import Path
import csv,json,statistics as st
from collections import defaultdict
from run import A,B
from acceptance import read,write,quantile
from data.score import load

def lines(path):
    with path.open(encoding='utf-8-sig') as stream:
        for row in stream: yield json.loads(row)

def trials():
    summary=[]
    for folder in ('detector','detector-jit','multi/*','sweep/*','scheduler/*','tile','tune','confirm','strict-final','ship-test','ship-one','experiments','final','hybrid','strict','all','one','results'):
        for file in sorted(A.glob(folder+'/*/summary.json')):
            d=file.parent
            s=read(file)
            assert s['success']==s['count'] and s['remaining']==0, d
            cfg=read(d/'command.json')
            requested=[
                x for x in lines(Path(cfg['args'][3])) if x['split']==s['split']]
            rows=list(lines(d/'rows.jsonl'))
            assert [x['id'] for x in requested]==[x['id'] for x in rows], d
            check=d.with_name(d.name.replace('-release-', '-stock-'))
            exact=0
            if check!=d and check.exists():
                for a,b in zip(lines(check/'rows.jsonl'),rows,strict=True):
                    assert all(a[k]==b[k] for k in ('id','text','confidence','ids','scores','boxes','error')), (d,b['id'])
                    exact+=1
            times=[x['ms'] for x in rows]
            summary.append(dict(group=d.parent.relative_to(A).as_posix(),name=d.name,split=s['split'],
                exact=exact,n=len(rows),rate=s['rate'],p50=st.median(times),p95=quantile(times,.95),p99=quantile(times,.99),
                cpuMs=s['cpuMs']/len(rows),cores=s['cores'],peakMiB=s['peak']/2**20,
                allocation=s['allocation']/len(rows),loadMs=s['loadMs'],firstMs=s['firstMs'],remaining=s['remaining']))
    write(B/'trials.csv',summary)
    print(len(summary),'rounds, exact comparisons:',sum(x['exact'] for x in summary))

def services():
    ref=load(A/'results/page-base-w4t1b1-r0/rows.jsonl')
    matches={}
    counts=defaultdict(int)
    out=[]
    for name in ['primary','mixture','scheduler','sustained','serial-page','threads2','threads4','final-v4','final-mix','ship-v4','ship-mix','soak']:
        for f in sorted((A/'http'/name).rglob('requests.jsonl')):
            for x in lines(f):
                k=x['id'],x['model']
                assert x['status']==200, (f,k)
                assert matches.setdefault(k,x['output'])==x['output'], (k,f)
                if k[1]=='v4' and k[0] in ref:
                    assert [(v['text'],v['confidence']) for v in x['output']]==[
                        (v['text'],v['confidence']) for v in ref[k[0]]['boxes']]
                counts[name]+=1
                out.append(dict(group=name,run=f.parent.name,**{key:x.get(key,'') for key in
                    ('seq','id','sha256','width','height','model','uploadBytes','status','ms','queueMs','decodeMs',
                     'detectMs','recognitionMs','boxes','wide','pixelWaitMs','moved','chunks')}))
    print(dict(counts),len(matches),'unique page/model pairs')
    for name in ('final-ort-clean','final-ov-clean','final-web'):
        for f in sorted((A/'http'/name).rglob('requests.jsonl')):
            for x in lines(f):
                out.append({k:(name if k=='group' else f.parent.name if k=='run' else x.get(k,'')) for k in out[0]})
    write(B/'requests.csv',out)
    for d in ('mixture','scheduler','primary','final-v4','final-mix'):
        path=A/'http'/d/'rounds.csv'
        if not path.exists():continue
        by=defaultdict(list)
        for x in csv.DictReader(path.open()): by[x['name'].rsplit('-r',1)[0]].append(x)
        for key,items in by.items():
            print(d,key,*(round(st.median(float(x[k]) for x in items),2) for k in ('rate','ms95','cpuMs','peakMiB','smallP95','largeP95') if k in items[0]))
    mem=read(A/'http/sustained/memory.json')
    print('RSS MiB at 5s intervals',[(i,round(st.median(x[1]/2**20 for x in mem if i<=x[0]<i+5),1)) for i in range(0,int(mem[-1][0])+1,5)])
if __name__=='__main__':
    services()
    trials()

