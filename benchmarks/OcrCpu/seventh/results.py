"""Recompute aggregates from private per-request evidence. Never export images or OCR text."""
from bench import A, B, ROOT, SETS, DATA, read
from statistics import median
from collections import defaultdict
from pathlib import Path
import csv, json, math, hashlib, shutil, sys
OUT=Path(__file__).resolve().parent/'results'

def save(name, rows):
    with (OUT/(name+'.csv')).open('w',encoding='utf8',newline='') as f:
        writer=csv.DictWriter(f,list(rows[0]),lineterminator='\n')
        writer.writeheader()
        for x in rows:writer.writerow({k:round(v,6) if isinstance(v,float) else v for k,v in x.items()})

def stat(d,stage,key,r,p,n):
    s=json.loads((p/'summary.json').read_bytes())
    rows=read(p/'rows.jsonl')
    assert len(rows)==s['count']==s['success']==len({x['id'] for x in rows})==n
    assert all(x['error'] is None for x in rows) and s.get('remaining',0)==0
    times=sorted(x['ms'] for x in rows)
    return dict(dataset=d,stage=stage,key=key,round=r,n=n,rate=s.get('rate',s.get('throughput')),
        p50=median(times),p95=times[math.ceil(n*.95)-1],p99=times[math.ceil(n*.99)-1],
        cpu_ms=s.get('cpuMs',s.get('cpu_ms'))/n,cores=s['cores'],peak_mib=s.get('peak',s.get('peak_rss'))/2**20,
        load_ms=s.get('loadMs',s.get('load_with_import_ms')),first_ms=s.get('firstMs',s.get('first_ms')))

def summarize(early):
    OUT.mkdir(exist_ok=True)
    raw=[]
    verified=[]
    for d,n in zip(SETS,[120,300]):
        old=ROOT/'full'/d/'f7base-0'
        new=ROOT/'full'/d/'f7final-0'
        assert (old/'sha256.txt').read_bytes()==(new/'sha256.txt').read_bytes()
        digests=(old/'sha256.txt').read_text().splitlines()
        assert len(digests)==n
        for i,digest in enumerate(digests):
            for folder in (old,new):
                assert hashlib.sha256((folder/f'output/{i:06}.bin').read_bytes()).hexdigest()==digest
        for r in range(3):
            for stage,keys in [('single',['f7base','f7final']),('det',['f7base','f7final','ov2']),
                    ('pages',['f7base','f7final']+([] if early else ['ov','torch']))]:
                for key in keys:
                    folder=ROOT/stage/d/f'{key}-{r}'
                    raw.append(stat(d,stage,key,r,folder,n))
            ref=read(DATA/d/'runs'/f'page-maomi-{r}'/'rows.jsonl')
            pred=read(ROOT/'pages'/d/f'f7final-{r}'/'rows.jsonl')
            assert [(x['id'],x['boxes']) for x in ref]==[(x['id'],x['boxes']) for x in pred]
            verified.append(dict(dataset=d,round=r,pages=n,boxes=sum(len(x['boxes']) for x in pred),
                different_boxes=0,probabilities=n*409600 if not r else '',different_bytes=0 if not r else ''))
    save('parity',verified)
    trials=[]
    for r in range(3):
        for key in ['f7base','f7ring','f7mean','f7vec']:
            trials.append(stat('rctw','det',key,r,ROOT/'tune/rctw'/f'{key}-{r}',120))
        for key in ['f5addr','f7panel','f7ctc','f7both']:
            folder=A/'sevenrec2'/f'crop-{key}-w4t1b1-r{r}'
            trials.append(stat('rctw','crop',key,r,folder,1124))
            cur=read(folder/'rows.jsonl')
            ref=read(DATA/'rctw/runs'/f'crop-maomi-{r}'/'rows.jsonl')
            for i,j in zip(cur,ref,strict=True):
                assert all(i[k]==j[k] for k in ('id','text','confidence','ids','scores'))
    save('trials',trials)
    save('rounds',raw)
    groups=defaultdict(list)
    for x in raw:groups[x['dataset'],x['stage'],x['key']].append(x)
    table=[]
    for (d,stage,key),xs in groups.items():
        assert len(xs)==3
        rates=[x['rate'] for x in xs]
        table.append(dict(dataset=d,stage=stage,key=key,n=xs[0]['n'],low=min(rates),high=max(rates),
            **{k:median(x[k] for x in xs) for k in list(xs[0])[5:]}))
        print(d,stage,key,*[round(table[-1][k],3) for k in ('rate','p95','cpu_ms','peak_mib')])
    save('median',table)
    for name in ['native-quality','native-timing','quality']:
        shutil.copyfile(ROOT/'quality'/f'{name}.csv',OUT/f'{name}.csv')
    shutil.copyfile(ROOT/'hybrid/results/summary.csv',OUT/'hybrid.csv')
    if early:return
    shutil.copyfile(ROOT/'service/http.csv',OUT/'http.csv')
    long=ROOT/'service/sustained.csv'
    if long.exists():
        shutil.copyfile(long,OUT/'sustained.csv')
    profile=[]
    for d in SETS:
        for key in ['f5addrp','f7profile']:
            p=ROOT/'profiles'/d/key
            for line in (p/'det.tsv').read_text().splitlines():
                idx,op,hits,ms=line.split('\t')
                profile.append(dict(dataset=d,key=key,node=idx,op=op,hits=hits,us_per_page=float(ms)*1000/40))
    save('profile',profile)

if __name__=='__main__':summarize('--early' in sys.argv)
