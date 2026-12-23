"""Aggregate individual requests, preserving per-round statistics and validating output isolation."""
import csv,json,math,statistics as st
from collections import defaultdict
from run import A,B
from data.score import load,score
def quantile(xs,p):
    return sorted(xs)[math.ceil(len(xs)*p)-1]
def read(path): return json.loads(path.read_text(encoding='utf8'))
def write(path,rows):
    if not rows: return
    with path.open('w',encoding='utf8',newline='') as stream:
        out=csv.DictWriter(stream,fieldnames=rows[0])
        out.writeheader()
        out.writerows(rows)
def summarize():
    data={key:load(A/'data'/f'{key}.jsonl','test') for key in ['pages','lines','detection','mobile','edges']}
    metrics,groups,report=[],[],[]
    baseline={}
    for key,kind in [('page','page'),('crop','line'),('pixels','det')]:
        baseline[kind]=load(A/'results'/f'{key}-base-w4t1b1-r0'/'rows.jsonl')
    for folder in ('results','one','all','hybrid','strict','aligned-test','detection','mobile','edges','final','cold','confirm','strict-final','ship-test','ship-one'):
        for path in sorted((A/folder).glob('*/summary.json')):
            d=path.parent
            s=read(path)
            if s['split']!='test': continue
            rows=load(d/'rows.jsonl')
            success=[x for x in rows.values() if x.get('error') is None]
            assert s['count']==len(rows) and len(success)==s['success']
            mode=s['mode']
            kind='line' if mode in ('crop','line','rec-net') else ('det' if mode in ('pixels','det-net') else 'page')
            dataKey=folder if folder in ('mobile','detection','edges') else ('lines' if kind=='line' else 'pages')
            labels=data[dataKey]
            assert rows.keys()==labels.keys(), (folder,d.name)
            time=[x['ms'] for x in success]
            pixels=sum(labels[x['id']]['width']*labels[x['id']]['height'] for x in success)
            n=len(success)
            count=sum(len(x['boxes'] or []) for x in success)
            values=dict(folder=folder,run=d.name,mode=mode,workers=s['workers'],round=int(d.name.split('-r')[-1]),
                n=n,failed=len(rows)-n,seconds=s['seconds'],rate=s['rate'],p50=st.median(time),
                p95=quantile(time,.95),p99=quantile(time,.99),cpuMs=s['cpuMs']/n,cores=s['cores'],
                loadMs=s['loadMs'],firstMs=s['firstMs'],rssMiB=s['working']/2**20,peakMiB=s['peak']/2**20,
                alloc=s['allocation']/n,controlled=s.get('controlled'),remaining=s.get('remaining'),
                gc0=s['gc'][0],gc1=s['gc'][1],gc2=s['gc'][2],boxes=count,linesPerSec=count/s['seconds'] if mode=='page' else '',
                msPerMP=sum(time)*1e6/pixels if not mode.endswith('-net') else '',
                **{key:sum(x[key] for x in success)/n for key in ('readMs','decodeMs','detMs','cropMs','recMs')})
            metrics.append(values)
            if folder=='edges':
                assert all(bool(rows[k]['error'])==(x['expected']=='reject') for k,x in labels.items())
                continue
            if mode.endswith('-net') or folder=='mobile': continue
            if folder in ('results','aligned-test','strict','detection','final','ship-test') and values['round']==0:
                ref=baseline[kind] if folder!='detection' else None
                grade,details=score(labels,rows,kind,ref)
                (d/'accuracy.json').write_text(json.dumps(grade,indent=1))
                (d/'accuracy.jsonl').write_text(''.join(json.dumps(x)+'\n' for x in details))
                report.append(dict(folder=folder,run=d.name,quality=grade['primary'],vsBaseline=grade.get('comparison')))
            if folder in ('results','one','all','hybrid','final','confirm','ship-test','ship-one') and s['fp32']:
                fields=('text','confidence','ids','scores','boxes')
                for k,x in rows.items():
                    if any(x[a]!=baseline[kind][k][a] for a in fields):
                        raise ValueError((d,k,x.get('error'),'mismatch'))
            buckets=defaultdict(list)
            for x in success:
                tag=labels[x['id']]
                buckets[tag['group']].append(x['ms'])
                if kind=='page':
                    mp=tag['width']*tag['height']/1e6
                    buckets['MP'+str(sum(mp>t for t in (.25,1,2,3)))].append(x['ms'])
                    buckets['boxes'+str(sum(len(x['boxes'])>t for t in (5,20,50,100)))].append(x['ms'])
            for name,v in buckets.items():
                groups.append(dict(folder=folder,run=d.name,mode=mode,group=name,n=len(v),p50=st.median(v),p95=quantile(v,.95),total=sum(v)))
    write(B/'rounds.csv',metrics)
    write(B/'groups.csv',groups)
    (B/'accuracy.json').write_text(json.dumps(report,indent=1))
    print(len(metrics),'rounds verified')
if __name__=='__main__': summarize()
