"""Fresh side-by-side replay. Requires the archived baseline source and pinned manifests."""
from run import A,B,M,run
from data.score import load,score
from acceptance import write,read,quantile
from pathlib import Path
import json,shutil,sys,subprocess,hashlib,statistics,os,argparse

def digest(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def build(tag,source):
    staging=A/'replay'/tag
    staging.mkdir(parents=True,exist_ok=False)
    shutil.copytree(B/'Runner',staging/B/'Runner',ignore=shutil.ignore_patterns('bin','obj'))
    for f in [*Path().glob('Directory.*'),Path('global.json')]:
        if f.is_file():shutil.copy(f,staging)
    for project in ('ModelKernels','Maomi.LLM.Runtime','Maomi.LLM.Runtime.Onnx','Maomi.LLM.Image*','Maomi.LLM.Runtime.Ocr*'):
        for d in (source/'src').glob(project):
            if d.is_dir():shutil.copytree(d,staging/'src'/d.name,ignore=shutil.ignore_patterns('bin','obj'))
    subprocess.run(['dotnet','build',staging/B/'Runner','-c','Release','-p:NuGetAudit=false','-o',A/tag],check=True)
def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--name',required=True)
    parser.add_argument('--before-root',type=Path,default=A/'http/frozen')
    parser.add_argument('--cpus',default='2,4,6,8')
    parser.add_argument('--quick',action='store_true',help='Only a single tuning round')
    options=parser.parse_args()
    cpus=[int(s) for s in options.cpus.split(',')]
    if not options.name.isalnum() or len(set(cpus))!=len(cpus):parser.error('alphanumeric name and distinct CPUs required')
    for name,value in [('v4.gguf','746e754d7e22c53661708a8e620f1c44d6da8d4fc963dd8281271db0b12300e7'),
                       ('det.onnx','193bab7a04fca699a6c82e6abb5b81bdb28177f0abd4062552b04908dafb19f8')]:
        if digest(M/name)!=value:raise ValueError(name)
    if not (options.before_root/'src').is_dir():raise FileNotFoundError('Supply --before-root with the original src tree')
    folder='repeat-'+options.name
    tags=[folder+'-old',folder+'-new']
    if any((A/name).exists() for name in [folder,*tags]):raise FileExistsError('Choose a fresh --name')
    for tag,src in zip(tags,[options.before_root,Path('.')]):build(tag,src)
    split='tune' if options.quick else 'test'
    results=[]
    for r in range(1 if options.quick else 3):
        for mode,kind,data in [('crop','line','lines'),('pixels','det','pages'),('page','page','pages')]:
            rows={}
            for tag in tags[::1 if r!=1 else -1]:
                n=len(cpus)
                run(folder,mode,tag,n,r=r,split=split,cpus=cpus,minimum=True)
                d=A/folder/f'{mode}-{tag}-w{n}t1b1-r{r}'
                meta=read(d/'summary.json')
                rows[tag]=load(d/'rows.jsonl')
                times=[x['ms'] for x in rows[tag].values()]
                results.append(dict(tag=tag,mode=mode,round=r,rate=meta['rate'],success=meta['success'],
                    count=meta['count'],p50=statistics.median(times),p95=quantile(times,.95),p99=quantile(times,.99),
                    cpuMs=meta['cpuMs']/len(times),peakMiB=meta['peak']/2**20))
            old,new=[rows[t] for t in tags]
            labels=load(A/'data'/f'{data}.jsonl',split)
            grade,_=score(labels,new,kind,old)
            (A/folder/f'{mode}-r{r}.json').write_text(json.dumps(grade,indent=2))
            assert old.keys()==new.keys()==labels.keys()
            for k in old:
                assert all(old[k][a]==new[k][a] for a in ('boxes','text','confidence','scores','ids')),k
            write(A/folder/'results.csv',results)
if __name__=='__main__':main()

