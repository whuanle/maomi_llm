"""Replay R2 vector files, and a matched, labelled MLQA slice for the four new math paths."""
from measure import *
import shutil,csv,json
r2=Path(os.environ.get('PREVIOUS_VECTORS','G:/embed-r2'))
stats=[];errors=[];events=[];ids=[]
def compare(m,mode,a,b):
    delta=quality.compare(a,b)
    assert delta['mismatches']==0 and delta['maxAbs']<=1e-4 and delta['minCos']>=.99999,delta
    errors.append(delta)
    ids.append(dict(model=m,set=mode,old=run.digest(exp/(a+'.bin')),new=run.digest(exp/(b+'.bin')),inputs=run.digest(exp/(mode+'.json'))))
    rows=[]
    quality.rank(m,mode,a,b,rows,events)
    original={(x['lang'],x['group']):x for x in rows if x['pair']=='OO'}
    for x in rows:
        baseline=original[x['lang'],x['group']]
        x['drop']=max(baseline[k]-x[k] for k in ('r1','r5','r10','mrr','ndcg'))
        assert x['drop']<=.0100000001 and (mode!='help' or x['r1']>=baseline['r1']),x
    stats.extend(rows)

def replay():
    for m in models+run.gg:
        for mode in ('help','qa-zh','qa-en'):
            b=f'new-{m}-{mode}-w4c8-r0'
            a='r2'+b[3:]
            if not (raw/(b+'.time')).exists():continue
            shutil.copyfile(r2/(b+'.bin'),exp/(a+'.bin'))
            shutil.copyfile(r2/(b+'.csv'),raw/(a+'.csv'))
            compare(m,mode,a,b)
    assert len(ids)==22

def subset():
    data=json.loads((exp/'qa-en.json').read_bytes())
    queries={k:x for k,x in data.items() if x['lang']=='en' and x['role']=='q'}
    passages={k for q in queries.values() for k in q['rel']}
    assert len(queries)==len(passages)==100
    selected={k:v for k,v in data.items() if k in queries or k in passages}
    assert len(selected)==200
    run.save(exp/'matched.json',selected)
    original=run.read
    try:
        for m in models[8:]:
            def read(model,mode,r=0):
                if mode=='qa-en':return [(k,run.render(model,x)) for k,x in selected.items()]
                return original(model,mode,r)
            run.read=read
            a,b=[bench.api(m,'qa-en',v,tag='-matched') for v in ('old','new')]
            compare(m,'matched',a,b)
    finally:run.read=original

if __name__=='__main__':
    if 'subset' not in sys.argv:replay()
    subset()
    quality.out=here
    for file,data in [('matched',stats),('matched-errors',errors),('matched-critical',events),('matched-hashes',ids)]:
        quality.emit(file,data)
    rows=[x for x in stats if x['group']=='all']
    print('groups',len(rows),'min overlap',min(x['overlap'] for x in rows),'max top change',max(x['topChangeRate'] for x in rows),'max drop',max(x['drop'] for x in rows))
