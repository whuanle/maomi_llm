from matrix2 import *
from functools import lru_cache
def oracle(m,mode,r):
    return cached(m,mode)
@lru_cache(None)
def cached(m,mode):
    name=f'base-{m}-{mode}-w4c8-r0'
    rows=list(csv.DictReader((Path('results')/(name+'.csv')).open()))
    vectors=np.fromfile(base/(name+'.bin'),'<f4').reshape(len(rows),-1)
    return {x['key']:(v,int(x['tokens']),int(x['truncated']=='True')) for x,v in zip(rows,vectors)}
service.oracle=oracle
service.out=raw
def test(v,ids,tests,tag='',**kwargs):
    ort=v=='ort'
    name='ort' if ort else 'fast'
    opts=dict(w=4,b=1 if ort else 8,t=1 if ort else 4,packed=int(not ort))|kwargs
    suffix='-'+v+tag
    needed=[(mode,c,r) for mode,c,r in tests if not (raw/(f"http-{name}-{ids[0]}-{mode}-w{opts['w']}b{opts['b']}t{opts['t']}p{opts['packed']}c{c}-r{r}"+suffix+'.json')).exists()]
    if needed:
        asyncio.run(service.bench(name,ids,needed,tag=suffix,web_override=exp/(v+'-web')/'Maomi.LLM.Web.dll',**opts))
for group in sys.argv[1:]:
    if group=='primary':
        for r in range(3):
            for m in models[:4]:
                for v in order(r,True):
                    test(v,[m],[('query',c,r) for c in (1,8,32)]+[('mixed',8,r),('doc',8,r)])
            for v in order(r):test(v,models[:4],[('multi',8,r)])
    if group=='stress':
        for m in models[:2]:
            test('new',[m],[('query',64,0),('query',1,0)],'-burst',queue=4)
            test('new',[m],[('query',32,0),('query',1,0)],'-expire',expiry=8)
            test('new',[m],[('query',c,0) for c in (2,4,16)])
    if group=='other':
        for m in models[4:]:test('new',[m],[('query',8,0)])
    if group=='balance':
        os.environ['MAOMI_EMBEDDING_BALANCE']='0'
        for r in range(3):
            for m in models[:3]:test('new',[m],[('query',c,r) for c in (8,32)]+[('mixed',8,r)],'-greedy')
