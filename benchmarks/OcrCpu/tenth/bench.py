"""Compare one, two and four sessions on the same CPU set. Run from the worktree root."""
from pathlib import Path
from statistics import median
import sys,subprocess,hashlib,json,math,csv
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from run import A,B,M,R,execute,order
ROOT=Path('G:/ocr-ten')
DATA=Path('G:/ocr-six')
OUT=B/'tenth/results'
CORES=[2,4,6,8]
def read(p):return [json.loads(x) for x in p.read_bytes().splitlines()]
def save(name,rows):
    OUT.mkdir(exist_ok=True)
    with (OUT/(name+'.csv')).open('w',encoding='utf8',newline='') as f:
        w=csv.DictWriter(f,list(rows[0]),lineterminator='\n')
        w.writeheader()
        w.writerows(rows)
def build(key,repo=Path('.')):
    subprocess.run(['dotnet','build',repo/B/'Runner','-c','Release','-p:NuGetAudit=false','-o',ROOT/key],check=True)
def run(stage,d,key,w,r,permits=4,dump=False):
    dst=ROOT/stage/d/f'{key}-{w}-{permits}-{r}'
    p=order(DATA/d/'det/manifest.jsonl',r)
    cores=CORES[:permits]
    sample=dst/'load.json'
    if not sample.exists():
        import psutil
        dst.mkdir(exist_ok=True,parents=True)
        pct=psutil.cpu_percent(interval=.4,percpu=True)
        sample.write_text(json.dumps([pct[i] for i in cores]))
    load=json.loads(sample.read_text())
    if key=='ov':
        execute(dst,[R/'venv/Scripts/python.exe',B/'reference/run.py','--engine','ov','--ov-static',
            '--manifest',p,'--model',M/'det.onnx','--out',dst,'--cpus',','.join(map(str,cores)),
            '--round',r,'--workers',w,'--threads',permits//w,'--reuse'],{},cores)
    else:
        env=dict(DOTNET_PROCESSOR_COUNT=str(permits),DOTNET_TieredCompilation='0',DOTNET_ReadyToRun='0',
            OCR_MIN_WORKERS='1',OCR_DUMP=str(int(dump)),OCR_DET_PERMITS=str(permits))
        execute(dst,['dotnet',ROOT/key/'Runner.dll','det-net',p,'test',dst,M/'v4.gguf',M/'det.onnx',w,True,'v4'],env,cores)
    s=json.loads((dst/'summary.json').read_bytes())
    rows=read(dst/'rows.jsonl')
    assert [x['id'] for x in rows]==[x['id'] for x in read(p) if x['split']=='test']
    assert s['count']==s['success']==len(rows) and not s.get('remaining')
    if key!='ov':assert w<=s['highWater']<=s['permits']==permits
    if dump:
        expected=Path('G:/ocr-seven/full')/d/'f7final-0'
        assert [x['id'] for x in rows]==[x['id'] for x in read(expected/'rows.jsonl')]
        hashes=(expected/'sha256.txt').read_text().splitlines()
        assert len(hashes)==len(rows)
        for i,digest in enumerate(hashes):
            assert hashlib.sha256((dst/f'output/{i:06}.bin').read_bytes()).hexdigest()==digest,(d,i)
    t=sorted(x['ms'] for x in rows)
    stats=dict(dataset=d,key=key,sessions=w,permits=permits,round=r,count=len(rows),
        rate=s.get('rate',s.get('throughput')),p50=median(t),p95=t[math.ceil(.95*len(t))-1],
        p99=t[math.ceil(.99*len(t))-1],cpu=s.get('cpuMs',s.get('cpu_ms'))/len(t),cores=s['cores'],
        high=s.get('highWater',''),peak=s.get('peak',s.get('peak_rss'))/2**20)
    stats.update(loadBefore=sum(load)/len(load),loadMax=max(load))
    print(d,key,w,*[round(stats[k],2) for k in ('rate','p50','p95','cpu','cores')],flush=True)
    return stats
def matrix(stage,configs,sets=('rctw','total'),rounds=3):
    rows=[]
    for r in range(rounds):
        for d in sets:
            for key,w,p in (configs[::-1] if r%2 else configs):
                rows.append(run(stage,d,key,w,r,p))
    save(stage,rows)
