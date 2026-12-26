"""Shared readers for human reports and static documentation."""
from stats import *
rows=raw(out/'summary.csv')
qa=[x for x in raw(out/'retrieval.csv') if x['group']=='all' and x['set'].startswith('qa-')]
labels=['BGE zh','MiniLM','BGE en','mE5','E5 en','GTE','mMiniLM','MPNet','Granite','Nomic','KaLM','Qwen3']
short=dict(zip(models,labels))
def pick(m,mode='query',eng='fast',layout='w4c8',layer='api'):
    return next(x for x in rows if (x['model'],x['mode'],x['engine'],x['layout'],x['layer'])==(m,mode,eng,layout,layer))
def web(m,c=8,mode='query',eng='fast',suffix='',prefix='w4b8t4p1'):
    return pick(m,mode,eng,prefix+'c'+str(c)+suffix,'http')
def num(x,k='qps'):return float(x[k])
def fmt(x,k='qps',d=1):
    return f'{num(x,k):.{d}f}' if x.get(k)!='' else '—'
def span(x,k='qps',d=1):
    return f'{fmt(x,k,d)} ({fmt(x,k+"Min",d)}–{fmt(x,k+"Max",d)})'
def best(m,mode='query',layer='api',engine=None):
    trial=[x for x in rows if x['layer']==layer and x['model']==m and x['mode']==mode and x['engine'] in ([engine] if engine else ['torch','ort']) and (layer=='api' or x['layout'].endswith('c8')) and int(float(x['sent']))=={'query':100,'doc':32,'bulk':1000}[mode] and x['rounds']=='3']
    return max(trial,key=num) if trial else None
def table(header,body):
    return '| '+' | '.join(header)+' |\n|'+'|'.join(['---']+['---:']*(len(header)-1))+'|\n'+'\n'.join('| '+' | '.join(str(item) for item in row)+' |' for row in body)
def ratio(x,y):return f'{num(x)/num(y):.3f}×' if y else '—'
def qscore(m,direction,code='NN'):
    return next(x for x in qa if x['model']==m and x['lang']==direction and x['pair']==code)
def lengths(m,engine):
    data=raw(out/'lengths.csv')
    return {n:median([num(x,'runMs') for x in data if x['model']==m and x['engine']==engine and x['layout']=='w1c1' and int(x['requested'])==n]) for n in [8,16,32,64,128,256,384,512] if n<=limit(m)}
def refname(x):
    return x['engine']+' '+x['layout'] if x else '—'
def check():
    for m in models:
        for mode in ['query','doc']:
            assert best(m,mode) and pick(m,mode)['rounds']=='3' and pick(m,mode,'base')['rounds']=='3',m
        for eng in ('base','fast'):assert web(m,eng=eng)['rounds']=='3'
    assert len(qa)==70
    for m in models[:4]:
        for n in [1,8,32]:assert web(m,n)['rounds']=='3'
        for mode in ['doc','mixed']:assert web(m,mode=mode)['rounds']=='3'
    for m in models[:2]:assert best(m,'bulk') and pick(m,'bulk')['rounds']=='3'
