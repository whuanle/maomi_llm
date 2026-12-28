"""Run from benchmarks/Embedding.Cpu. Keep R1 references and current measurements separate."""
from pathlib import Path
import sys,os,shutil,hashlib,json,csv,subprocess,time
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import run,service,quality
from run import models
import psutil,numpy as np
from statistics import median
base=run.lab
exp=Path(os.getenv('EMBED_R2','G:/embed-r2'))
here=Path(__file__).resolve().parent
raw=here/'raw'
raw.mkdir(exist_ok=True)
exp.mkdir(exist_ok=True)
for src in base.glob('*.json'):
    if src.stem.split('-')[0] in ['qa','warm','query','doc','help']:
        shutil.copyfile(src,exp/src.name)
run.lab=quality.lab=exp
run.out=quality.out=raw
def api(m,mode,v,r=0,w=4,c=8,n=0,tag=''):
    name=f'{v}-{m}-{mode}-w{w}c{c}-r{r}{tag}'
    if not ((raw/(name+'.time')).exists() and (exp/(name+'.bin')).exists()):
        run.execute(m,mode,v,w,c,r,n,flags=['packed'],tag=tag)
    return name
def check(name,ref):
    a,u=quality.vectors(name)
    if isinstance(ref,str):b,v=quality.vectors(ref)
    else:b,v=ref
    assert [(x['key'],x['tokens'],x['truncated']) for x in a]==[(x['key'],x['tokens'],x['truncated']) for x in b],name
    diff=np.abs(u-v)
    cos=(u*v).sum(1)/(np.linalg.norm(u,axis=1)*np.linalg.norm(v,axis=1))
    assert diff.max()<=1e-4 and cos.min()>=.99999,name
    return dict(run=name,count=len(a),maxAbs=diff.max(),mae=diff.mean(),minCos=cos.min(),worst=a[diff.max(1).argmax()]['key'])
def dev(version):
    for i in [3,7,6,9,8]:
        for mode,n in [('query',100),('doc',12)]:
            for r in range(3):
                names={v:api(models[i],mode,v,r,n=n,tag='-dev') for v in (['old',version] if r!=1 else [version,'old'])}
                result=check(names[version],names['old'])
                def elapsed(v):return float(next(csv.DictReader((raw/(names[v]+'.time')).open()))['ms'])
                print('AB',i,mode,r,round(elapsed('old')/elapsed(version),3),result['maxAbs'],flush=True)
if __name__=='__main__':
    psutil.Process().cpu_affinity([13,14,15])
    if sys.argv[1]=='dev':dev(sys.argv[2])
