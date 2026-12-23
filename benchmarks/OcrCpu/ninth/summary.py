"""Recompute every published detector rate, quantile and deadline count from per-request rows."""
from bench import *

def aggregate():
    with (OUT/'matrix.csv').open() as f: runs=list(csv.DictReader(f))
    assert len(runs)==90
    groups=[]
    for d,count in [('rctw',120),('total',300)]:
        for w in (1,2,4):
            for key in ('base','final','ov'):
                rows=[x for x in runs if (x['dataset'],int(x['sessions']),x['key'])==(d,w,key)]
                assert sorted(int(x['round']) for x in rows)==list(range(5))
                over=0
                for x in rows:
                    folder=ROOT/'matrix'/d/f"{key}-{w}-4-{x['round']}"
                    timing=read(folder/'rows.jsonl')
                    meta=json.loads((folder/'summary.json').read_bytes())
                    settings=json.loads((folder/'command.json').read_bytes())
                    assert settings['cpus']==CORES and meta['success']==count==len(timing)
                    if key=='ov':
                        assert meta['workers']==w and meta['threads']*w==4 and meta['details']['static']
                        wall=meta['wall_ms']/1000
                    else:
                        assert meta['remaining']==0 and meta['workers']==w and meta['highWater']<=meta['permits']==4
                        assert meta['fp32'] and meta['avx2'] and meta['fma']
                        wall=meta['seconds']
                    assert math.isclose(count/wall,float(x['rate']),rel_tol=1e-6)
                    values=sorted(t['ms'] for t in timing)
                    assert math.isclose(values[math.ceil(.95*count)-1],float(x['p95']))
                    over+=sum(t>20 for t in values)
                def m(field,op=median):return op(float(x[field]) for x in rows)
                groups.append(dict(dataset=d,sessions=w,key=key,pages=count*5,rate=m('rate'),rateMin=m('rate',min),
                    rateMax=m('rate',max),p50=m('p50'),p95=m('p95'),p95Min=m('p95',min),p95Max=m('p95',max),
                    p99=m('p99'),cpu=m('cpu'),cores=m('cores'),peak=m('peak'),over20ms=over))
                print(d,w,key,*[round(m(k),2) for k in ['rate','p50','p95','p99','cpu','cores']],over)
    save('median',groups)

def dispatch():
    stats=[]
    for name in ['trace','aftertrace']:
        with (OUT/(name+'.csv')).open() as f: rows=list(csv.DictReader(f))
        for w in (1,2):
            part=[r for r in rows if int(r['sessions'])==w]
            hits=[sum(int(r['hits']) for r in part if int(r['participants'])==i) for i in range(1,5)]
            stats.append(dict(stage=name,sessions=w,dispatches=sum(hits),one=hits[0],two=hits[1],three=hits[2],four=hits[3],
                              wall_us=sum(float(r['total_us']) for r in part),
                              join_us=sum(float(r['join_us']) for r in part)))
    save('dispatch',stats)

if __name__=='__main__':
    aggregate()
    dispatch()
