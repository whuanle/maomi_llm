"""Count the actual 1x1 operations and compare with their independent diagnostic timers."""
from run import A,B
from acceptance import write,read
from data.score import load,score
import json,statistics,collections
def compact():
    lines=[s.split(',') for s in (A/'experiments/page-counts-w1t1b1-r0/run.log').read_text().splitlines() if s.startswith(('dense,','panel,'))]
    times=[]
    for line in (A/'diag-final/rec.tsv').read_text().splitlines():
        i,layer,n,t=line.split('\t')
        if int(i)<=229 and layer.startswith('Conv:') and layer.endswith('x1x1') and 'x1x1:' not in layer:
            times.append((int(i),float(t)))
    assert len(lines)==len(times)*328
    rows=[]
    for i,(node,t) in enumerate(times):
        group=lines[i::len(times)]
        assert all(q[:4]==group[0][:4] for q in group)
        k,n,pixels=map(int,group[0][1:4])
        kept=sum(int(q[4]) for q in group)
        macs=k*n*kept
        rows.append(dict(node=node,channels=k,outputs=n,pixels=pixels,lines=len(group),kept=kept,
                    denseMAC=k*n*pixels*len(group),actualMAC=macs,ms=t,GFLOPS=2*macs/t/1e6))
    write(B/'work.csv',rows)
    totals=[sum(q[k] for q in rows) for k in ('denseMAC','actualMAC','ms')]
    print('work',totals,'savings',1-totals[1]/totals[0],'GFLOPS',2*totals[1]/totals[2]/1e6)
def families():
    out=[]
    for p in sorted(A.glob('multi/*/crop-release-*-r0/rows.jsonl')):
        split=read(p.parent/'summary.json')['split']
        data=load(A/'data/lines.jsonl',split)
        q,_=score(data,load(p),'line',load(p.parent.with_name(p.parent.name.replace('-release-','-stock-'))/'rows.jsonl'))
        out.append(dict(family=p.parent.parent.name,split=split,**q['primary'],**q['comparison']))
    write(B/'families.csv',out)
def variance():
    groups=collections.defaultdict(list)
    for folder in ('experiments','final','multi/*','detector','detector-jit','tile','tune','confirm','strict-final','ship-test','ship-one','scheduler/*','hybrid','all','one'):
        for p in sorted(A.glob(folder+'/*/summary.json')):
            g=(p.parent.parent.relative_to(A).as_posix(),p.parent.name.rsplit('-r',1)[0])
            groups[g].append(read(p))
    out=[]
    for (folder,name),v in groups.items():
        def med(k):return statistics.median(s[k] for s in v)
        vals=[s['rate'] for s in v]
        out.append(dict(folder=folder,name=name,n=v[0]['count'],rounds=len(vals),rate=med('rate'),low=min(vals),high=max(vals),
                    loadMs=med('loadMs'),firstMs=med('firstMs'),cpuMs=med('cpuMs')/v[0]['count'],cores=med('cores'),
                    reserved=med('controlled'),peakMiB=med('peak')/2**20,remaining=max(s['remaining'] for s in v)))
    write(B/'variance.csv',out)
if __name__=='__main__':compact();families();variance()

