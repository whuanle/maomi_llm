"""Recompute paired comparisons, pressure by process and HTTP memory samples."""
from bench import ROOT, OUT, CORES, median, json, csv, math, read, save

def table(name):
    with (OUT/(name+'.csv')).open(encoding='utf8') as f:
        return list(csv.DictReader(f))

def compare(name,old,new,rounds):
    rows=table(name)
    pairs=[]
    for dataset in ['rctw','total']:
        for w in (['2'] if name=='recheck' else ['1','2','4']):
            for r in range(rounds):
                items=[x for x in rows if (x['dataset'],x['sessions'],int(x['round']))==(dataset,w,r)]
                a,=[x for x in items if x['key']==old]
                b,=[x for x in items if x['key']==new]
                assert a['count']==b['count'] and a['permits']==b['permits']=='4'
                def get(row,k): return float(row[k])
                pairs.append(dict(dataset=dataset,sessions=w,round=r,
                    first=next(x['key'] for x in items if x['key']!= 'ov'),
                    loadOld=a['loadBefore'],loadNew=b['loadBefore'],
                    coresOld=a['cores'],coresNew=b['cores'],
                    ratePercent=100*(get(b,'rate')/get(a,'rate')-1),
                    p95ChangeMs=get(b,'p95')-get(a,'p95'),
                    cpuChangeMs=get(b,'cpu')-get(a,'cpu')))
    save(name+'-pairs',pairs)
    for rule in ['all','pre25','cores3.5','both']:
        def selected(x):
            low=max(float(x[k]) for k in ['loadOld','loadNew'])<25
            used=min(float(x[k]) for k in ['coresOld','coresNew'])>=3.5
            return {'all':True,'pre25':low,'both':low and used,'cores3.5':used}[rule]
        group=[x for x in pairs if selected(x)]
        if not group: continue
        print(name,rule,len(group),'rate+,p95-,cpu-',sum(x['ratePercent']>0 for x in group),
              sum(x['p95ChangeMs']<0 for x in group),sum(x['cpuChangeMs']<0 for x in group))

def single():
    rows=table('one')
    assert len(rows)==18
    for d,n in [('rctw',120),('total',300)]:
        for k in ['base','final','ov']:
            group=[x for x in rows if x['dataset']==d and x['key']==k]
            assert sorted(x['round'] for x in group)==['0','1','2']
            for x in group:
                folder=ROOT/'one'/d/f"{k}-1-1-{x['round']}"
                meta=json.loads((folder/'summary.json').read_bytes())
                assert json.loads((folder/'command.json').read_bytes())['cpus']==CORES[:1]
                assert meta['workers']==1 and meta['success']==n
                if k=='ov':
                    assert meta['threads']==1 and meta['details']['static'] and meta['cpus']==CORES[:1]
                    seconds=meta['wall_ms']/1000
                else:
                    assert meta['permits']==meta['highWater']==1 and meta['fp32'] and meta['fma']
                    seconds=meta['seconds']
                assert math.isclose(n/seconds,float(x['rate']),rel_tol=1e-6)
            print('one',d,k,*[round(median(float(x[f]) for x in group),2) for f in ['rate','p95','cpu','cores']])

def http():
    for stage in ['service','document']:
        rows=table(stage)
        assert len(rows)==12
        for d in ['rctw','total']:
            for r in range(3):
                def config(k):
                    path=ROOT/(stage+'-'+k)/d/f'raw-{r}'/'config.json'
                    return json.loads(path.read_bytes())
                a,b=config('base'),config('final')
                for key in ('cpus','manifest','seed','weights','tieredCompilation','readyToRun'):
                    assert a[key]==b[key],key
                assert a['cpus']==CORES
                assert a['args']['binary'] and b['args']['binary']
                assert a['args']['clients']==b['args']['clients']==8
                aa,bb=a['assemblies'],b['assemblies']
                assert aa.keys()==bb.keys()
                assert [k for k in aa if aa[k]!=bb[k]]==['Maomi.LLM.Runtime.Ocr.PpOcrV6.Tiny.Det.Fp32.dll']
            for k in ['base','final']:
                group=[x for x in rows if x['dataset']==d and x['key']==k]
                assert sorted(x['round'] for x in group)==['0','1','2']
                print(stage,d,k,*[round(median(float(x[f]) for x in group),2) for f in
                      ['rate','ms95','queueMs'+'95','peakMiB','cpuMs']])
    stages=[]
    for d in ['rctw','total']:
        for k in ['base','final']:
            for r in range(3):
                records=read(ROOT/('document-'+k)/d/f'raw-{r}'/'requests.jsonl')
                assert all(x['status']==200 for x in records)
                means={name:sum(x[name] for x in records)/len(records)
                       for name in ['ms','queueMs','decodeMs','detectMs','recognitionMs']}
                stages.append(dict(dataset=d,key=k,round=r,requests=len(records),**means))
    save('stages',stages)
    long,=table('sustained')
    assert long['success']==long['requests']=='2400'
    assert long['checkedLines']==long['checkedBoxes']=='9600'
    samples=json.loads((ROOT/'sustained/rctw/raw-0/memory.json').read_bytes())
    wall=float(long['wallSec'])
    assert samples[-1][0]==wall
    chunks=[]
    for i in range(10):
        sample=[m/2**20 for t,m,_ in samples if min(int(10*t/wall),9)==i]
        chunks.append(dict(window=i+1,endSec=(i+1)*wall/10,samples=len(sample),
                           medianMiB=median(sample),peakMiB=max(sample),lastMiB=sample[-1]))
    assert max(x['peakMiB'] for x in chunks)==float(long['peakMiB'])
    assert chunks[-1]['lastMiB']==float(long['endMiB'])
    assert sum(x['samples'] for x in chunks)==len(samples)
    save('memory',chunks)

if __name__=='__main__':
    compare('recheck','eight','base',4)
    compare('matrix','base','final',5)
    http()
    single()
