"""Serial replay. Group names deliberately differ from round2/http2.py."""
from measure import *
import verify,validate,shutil,csv
verify.raw=validate.raw=raw
validate.here=here

def primary():
    for r in range(3):
        for i,m in enumerate(models[:4]):
            for v in matrix2.order(r,True):
                http2.test(v,[m],[('query',c,r) for c in (1,8,32)]+[('mixed',8,r),('doc',8,r)])
        for v in matrix2.order(r):
            http2.test(v,models[:4],[('multi',8,r)])

def stress():
    for m in models[:2]:
        http2.test('new',[m],[('query',64,0),('query',1,0)],'-burst',queue=4)
        http2.test('new',[m],[('query',32,0),('query',1,0)],'-expire',expiry=8)
        http2.test('new',[m],[('query',c,0) for c in (2,4,16)])
    for m in models[4:]:http2.test('new',[m],[('query',8,0)])

def additional():
    for i in (5,8,9):
        for r in range(3):
            for v in matrix2.order(r):
                m=models[i]
                bench.api(m,'length',v,r,1,1)
                bench.api(m,'query',v,r,1,1)
                if i==5:
                    for mode in ('query','doc'):
                        run.execute(m,mode,v,1,8,r,flags=['packed','batch'],tag='-batch')
                        print(bench.check(f'{v}-{m}-{mode}-w1c8-r{r}-batch',bench.api(m,mode,'new',r)))

def manifest():
    data=[]
    for version in ['old','old-web','new','new-web','rope','panel','window','sched-web','large']:
        for file in sorted((exp/version).glob('*.dll')):
            if file.name.startswith(('Maomi.LLM.Runtime.Embedding','Maomi.LLM.Web.','Embedding.Cpu.')) or file.name=='Maomi.LLM.Runtime.dll':
                data.append(dict(version=version,name=file.name,bytes=file.stat().st_size,sha256=run.digest(file)))
    quality.out=here
    quality.emit('build',data)
    quality.out=raw

if __name__=='__main__':
    for group in sys.argv[1:]:
        print('start',group,flush=True)
        if group=='large':matrix2.native([8,9,10,11])
        elif group=='small':matrix2.native(range(8))
        elif group=='http':primary()
        elif group=='overload':stress()
        elif group=='extra':additional()
        elif group=='qa':verify.qa()
        elif group=='bulk':verify.bulk()
        elif group=='validate':validate.validate()
        elif group=='manifest':manifest()
        else:raise ValueError(group)
        print('finished',group,flush=True)
