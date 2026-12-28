"""Cross-check raw FP32 vectors. Requires the private R1 baselines and completed R2 runs."""
from verify import *
from run import digest
import re,zipfile
def validate():
    errors=[];retrieval=[];events=[];indexes=[];processed=set()
    def compare(before,after):
        if (before,after) in processed:return
        processed.add((before,after))
        error=quality.compare(before,after)
        assert error['mismatches']==0 and error['minCos']>=.99999 and error['maxAbs']<=1e-4,error
        errors.append(error)
    for f in sorted(raw.glob('new-*.time')):
        name=f.stem
        m,mode,w,r,tag=re.fullmatch(r'new-(.+)-(query|doc|help|qa-en|qa-zh|length|bulk)-(\w+)-r(\d+)(.*)',name).groups()
        if tag or w=='w1c1' and mode=='length':
            compare(name.replace('new-','old-',1),name)
            continue
        if mode in ('doc','query'):
            compare(name.replace('new-','old-',1),name)
            if m in models[:6] and w=='w4c8':compare(name,f'ort-{m}-{mode}-w4t1b1-r{r}')
            for layout in ['t4b1','t4b1-full']:
                target=f'torch-{m}-{mode}-t4b1-r{r}'+('-full' if layout.endswith('full') else '')
                if (base/(target+'.bin')).exists():compare(name,historical(target))
            continue
        for generation in ['base','fast']:
            prior=f'{generation}-{m}-{mode}-{w}-r{r}'
            if mode=='bulk' and not (base/(prior+'.bin')).exists():continue
            compare(historical(prior),name)
            if mode.startswith('qa-') or mode=='help':
                stats=[];critical=[]
                quality.rank(m,mode,prior,name,stats,critical)
                indexes.append(dict(name=prior,sha256=digest(base/(prior+'.bin')),current=digest(exp/(name+'.bin'))))
                ref={(x['lang'],x['group']):x for x in stats if x['pair']=='OO'}
                for x in stats:
                    old=ref[x['lang'],x['group']]
                    drop=max(old[k]-x[k] for k in ('r1','r5','r10','mrr','ndcg'))
                    x.update(previous=generation,maxDrop=drop)
                    assert drop<=.0100000001 and (mode!='help' or x['r1']>=old['r1']),x
                retrieval.extend(stats)
                events.extend(x|dict(previous=generation) for x in critical)
    assert len(indexes)==44,len(indexes)
    quality.out=here
    for name,rows in [('numeric',errors),('retrieval',retrieval),('critical',events),('indexes',indexes)]:quality.emit(name,rows)
    with zipfile.ZipFile(here/'vectors.zip','w',zipfile.ZIP_DEFLATED) as z:
        import io
        s=io.StringIO()
        w=csv.writer(s)
        w.writerow('first second key tokens truncated dim norm maxAbs mae cosine'.split())
        w.writerows(quality.details)
        z.writestr('vectors.csv',s.getvalue())
    print('PASS',sum(x['count'] for x in errors),max(x['maxAbs'] for x in errors),min(x['minCos'] for x in errors))
    for generation in ['base','fast']:
        allgroups=[x for x in retrieval if x['group']=='all' and x['previous']==generation]
        print(generation,len(allgroups),min(x['overlap'] for x in allgroups),max(x['topChangeRate'] for x in allgroups),max(x['maxDrop'] for x in allgroups))
if __name__=='__main__':validate()
