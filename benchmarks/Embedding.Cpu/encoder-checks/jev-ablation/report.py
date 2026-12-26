from pathlib import Path
import numpy as np, json, csv, statistics as stats
rows=[]
for p in sorted(Path().glob("jevembed-*.jsonl")):
    data=[json.loads(s) for s in p.read_text().splitlines() if s]
    if len(data)!=12: continue
    name=data[0]["name"]
    base=[json.loads(s) for s in Path(name+"-base-0.jsonl").read_text().splitlines()]
    refs={}
    for kind in ('query','doc'):
        key=f'torch-{name}-{kind}-t4b1-r0'
        meta=list(csv.DictReader(open('G:/maomi-embedding/benchmarks/Embedding.Cpu/results/'+key+'.csv')))
        vec=np.fromfile('../'+key+'.bin',dtype='<f4').reshape(len(meta),-1)
        for r,v in zip(meta,vec):
            refs[r['key']]=(int(r['tokens']),v)
    ref=np.array([refs[r['key']][1] for r in data[1:]],dtype='float64')
    assert all(r['n']==refs[r['key']][0] for r in data[1:])
    y=np.array([r['vector'] for r in base],dtype=np.float32).astype('float64')
    x=np.array([r['vector'] for r in data],dtype=np.float32).astype('float64')
    assert [r['key'] for r in data]==[r['key'] for r in base]
    d=np.abs(x-y)
    cos=(x*y).sum(axis=1)/np.linalg.norm(x,axis=1)/np.linalg.norm(y,axis=1)
    report=dict(model=name,mode=data[0]['mode'],round=p.stem[-1],loadMs=round(data[0]['load'],3),firstMs=round(data[0]['ms'],3),peakMiB=round(max(r["peak"] for r in data)/2**20,3),reservedMiB=round(data[0]["reserved"]/2**20,3),maxAbs=float(d.max()),meanAbs=float(d.mean()),minCos=float(cos.min()),maxNormError=float(np.abs(np.linalg.norm(x,axis=1)-1).max()),PyTorchMaxAbs=float(np.abs(x[1:]-ref).max()),PyTorchMeanAbs=float(np.abs(x[1:]-ref).mean()),PyTorchMinCos=float(((x[1:]*ref).sum(axis=1)/np.linalg.norm(x[1:],axis=1)/np.linalg.norm(ref,axis=1)).min()))
    for group in ['query','doc']:
        ms=[r['ms'] for r in data if r['group']==group]
        report[group+'P50']=round(stats.median(ms),3)
        report[group+'Rps']=round(1000*len(ms)/sum(ms),4)
    rows.append(report)
    print(p.stem,report["queryRps"],report["docRps"],report["maxAbs"],report["PyTorchMaxAbs"])
if rows:
    with open("summary.csv","w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
assert len(rows)==20
assert all(r["PyTorchMaxAbs"] < 1e-4 and r["PyTorchMinCos"] > .99999 and r["maxNormError"]<1e-5 and r["reservedMiB"] <= 6144 and r["peakMiB"] <= 6144 for r in rows)
assert all(r["maxAbs"]==0 for r in rows if r["mode"]=="compact")
