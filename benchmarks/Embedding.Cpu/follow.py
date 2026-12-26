from matrix import *
from pathlib import Path
import itertools
def refresh():
    # Preserve the v1 timings before replaying the five affected r0 tests.
    for i in [3,6,7,8,9]:
        m=models[i]
        for mode,w,c in [('query',4,8),('doc',4,8)]+([('query',1,1)] if i==3 else []):
            name=f'fast-{m}-{mode}-w{w}c{c}-r0'
            for rootdir,ext in [(out,'.time'),(out,'.csv'),(lab,'.bin')]:
                first=rootdir/('v1-'+name+ext)
                if not first.exists():shutil.copyfile(rootdir/(name+ext),first)
            execute(m,mode,'fast',w,c)
def test(ver,ids,tests,*args,**kw):
    try:asyncio.run(bench(ver,ids,tests,*args,**kw))
    except Exception:
        traceback.print_exc()
        raise
def primary():
    # One actuation per model keeps unrelated working sets out of the measurement.
    for r in range(3):
        for i,m in enumerate(models):
            if r and i>=4:continue
            tests=[('query',c,r) for c in ([1,8,32] if i<4 else [8])]
            if i<4:tests+=[('mixed',8,r),('doc',8,r)]
            if i==0 and r==0:tests+=[('query',c,0) for c in [2,4,16]]
            for v in (['fast','base'] if r==1 else ['base','fast']):
                test(v,[m],tests,*choice(i))
            if i<4:
                opts=[(1,1,4),(4,1,1),(1,8,4)]
                for w,b,t in (opts[::-1] if r==1 else opts):
                    test('ort',[m],[('query',8,r)],w,b,t,0)
        test('fast',models[:4],[('multi',8,r)])
def stress():
    for m in models[:2]:
        test('fast',[m],[('query',c,0) for c in (1,8,32)],1,8,4,0,tag='-default')
        test('fast',[m],[('query',8,0)],1,8,1,1,mask=(0,),tag='-one')
        test('fast',[m],[('query',c,0) for c in [64,1]],4,8,4,queue=4,tag='-burst')
        test('fast',[m],[('query',32,0),('query',1,0)],4,8,4,expiry=8,tag='-expire')
        for hz in [100,250,400,600,900]:
            test('fast',[m],[('query',64,0)],4,8,4,rate=hz,tag=f'-rate{hz}')
        test('fast',[m],[('query',64,0)],4,8,4,rate=200 if m==models[0] else 350,tag='-soak')
def extra():
    for r in (1,2):
        for m in models[4:]:
            for v in (['fast','base'] if r==1 else ['base','fast']):
                for mode in ('query','doc'):execute(m,mode,v,r=r)
                test(v,[m],[('query',8,r)],4,8,4)
if __name__=='__main__':
    psutil.Process().cpu_affinity([12,13,14,15])
    for arg in sys.argv[1:]:{'primary':primary,'stress':stress,'refresh':refresh,'extra':extra}[arg]()
