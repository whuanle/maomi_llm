"""Read raw vectors from the original run. Stable, exhaustive FP64 cosine rankings."""
from run import *
import math,sys,io
details=[]
os.environ['OPENBLAS_NUM_THREADS']='1'
import numpy as np
def vectors(name):
    rows=list(csv.DictReader((out/(name+'.csv')).open()))
    a=np.fromfile(lab/(name+'.bin'),'<f4').reshape(len(rows),-1).astype('d')
    assert np.isfinite(a).all() and all(int(x['dim'])==a.shape[1] for x in rows)
    mag=np.linalg.norm(a,axis=1)
    assert abs(mag-1).max()<1e-4,(name,mag.min(),mag.max())
    return rows,a
def emit(fn,rows):
    if not rows:return
    with (out/(fn+'.csv')).open('w',newline='',encoding='utf8') as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
def compare(a,b):
    x,u=vectors(a);y,v=vectors(b)
    if len(y)<len(x) and b.startswith('torch-jevembed') and len(y) in (4,16):
        x=x[:len(y)];u=u[:len(y)]
    assert len(x)==len(y) and [i['key'] for i in x]==[i['key'] for i in y],(a,b)
    mismatches=sum((i['tokens'],i['truncated'])!=(j['tokens'],j['truncated']) for i,j in zip(x,y))
    err=np.abs(u-v)
    cos=np.sum(u*v,1)/np.linalg.norm(u,axis=1)/np.linalg.norm(v,axis=1)
    norms=np.linalg.norm(v,axis=1)
    for i,(src,alt) in enumerate(zip(x,y)):
        details.append((a,b,src['key'],alt['tokens'],alt['truncated'],alt['dim'],float(norms[i]),float(err[i].max()),float(err[i].mean()),float(cos[i])))
    return dict(first=a,second=b,count=len(x),dim=u.shape[1],mismatches=mismatches,maxAbs=err.max(),mae=err.mean(),p95Abs=np.quantile(err.max(1),.95),minCos=cos.min(),p05Cos=np.quantile(cos,.05),medianCos=np.median(cos),maxNormError=max(abs(np.linalg.norm(z,axis=1)-1).max() for z in (u,v)),worst=x[err.max(1).argmax()]['key'])
def scores(rel,order):
    found=rel[order];total=(rel>0).sum()
    assert total>0
    gains=lambda a:np.sum((2.**a-1)/np.log2(2+np.arange(len(a))))
    r=[float(np.sum(found[:i]>0)/total) for i in (1,5,10)]
    return r+[next((1/(k+1) for k,x in enumerate(found[:10]) if x>0),0),gains(found[:10])/gains(np.sort(rel)[::-1][:10])]
def rank(m,mode,base,fast,stats,events):
    data=json.loads((lab/(mode+'.json')).read_bytes())
    rows,u=vectors(base);_,v=vectors(fast)
    assert list(data)==[x['key'] for x in rows]
    u/=np.linalg.norm(u,axis=1)[:,None];v/=np.linalg.norm(v,axis=1)[:,None]
    for dl in ('zh','en'):
        D=[i for i,x in enumerate(data.values()) if x['lang']==dl and x['role']=='d']
        if not D:continue
        docs=[rows[i]['key'] for i in D]
        for ql in ('zh','en'):
            Q=[i for i,x in enumerate(data.values()) if x['lang']==ql and x['role']=='q']
            labels=np.array([[data[rows[i]['key']]['rel'].get(k,0) for k in docs] for i in Q])
            mixed=np.where((np.arange(len(D))%2==1)[:,None],v[D],u[D])
            for code,q,d in [('OO',u[Q],u[D]),('NO',v[Q],u[D]),('ON',u[Q],v[D]),('NN',v[Q],v[D]),('NM',v[Q],mixed)]:
                sim=q@d.T
                top=np.argsort(-sim,kind='stable')[:,:10]
                if code=='OO':old=top.copy();oldSim=sim.copy()
                vals={}
                for j,i in enumerate(Q):
                    k=rows[i]['key'];sub=['all','q<=32' if int(rows[i]['tokens'])<=32 else 'q>32']
                    if mode=='help':sub+=['code' if any(x in data[k]['text'] for x in ('E401','E403')) else 'other']
                    if any(rows[D[l]]['truncated']=='True' for l in np.flatnonzero(labels[j])):sub+=['truncatedGold']
                    if oldSim[j,old[j,0]]-oldSim[j,old[j,1]]<.01:sub+=['margin<.01']
                    cutoff=3 if mode=='help' else 10
                    overlap=len(set(top[j,:cutoff])&set(old[j,:cutoff]))/cutoff
                    changed=old[j,0]!=top[j,0]
                    margin=sim[j,top[j,0]]-sim[j,top[j,1]]
                    metrics=scores(labels[j],top[j])+[overlap,int(changed),margin]
                    if mode=='help' and margin==0:metrics[0]=0
                    for group in sub:vals.setdefault(group,[]).append(metrics)
                    if changed or (code=='NN' and (margin<.001 or overlap<1)):
                        events.append(dict(model=m,set=mode,lang=ql+dl,pair=code,key=k,old=docs[old[j,0]],new=docs[top[j,0]],margin=margin,overlap=overlap))
                for group,values in vals.items():
                    avg=np.mean(values,axis=0)
                    stats.append(dict(model=m,set=mode,lang=ql+dl,pair=code,group=group,n=len(values),docs=len(docs),**dict(zip(['r1','r5','r10','mrr','ndcg','overlap','topChangeRate','margin'],avg))))
def main():
    stats=[];events=[];errors=[];assets=[];tokenchecks=[]
    for m in models+gg:
        for mode in ['help','qa-en','qa-zh','query','doc','length']:
            base=f'base-{m}-{mode}-w4c8-r0'
            fast=base.replace('base-','fast-',1)
            if not (lab/(base+'.bin')).exists():continue
            assets.append(dict(model=m,set=mode,sha256=digest(lab/(base+'.bin')),layout='float32-le',idOrder=base+'.csv'))
            if (lab/(fast+'.bin')).exists():
                errors.append(compare(base,fast))
                if mode.startswith('qa') or mode=='help':rank(m,mode,base,fast,stats,events)
            if mode=='help' and (lab/(base.replace('base-','default-',1)+'.bin')).exists():errors.append(compare(base,base.replace('base-','default-',1)))
            if mode=='help' and m in gg:errors.append(compare('base-minilm-l6-v2-help-w4c8-r0',base))
    # Check each recorded timing run, including single-thread and explicit batch
    # layouts. Round r uses a deterministic shuffle separate from other rounds.
    import re
    seen={(e['first'],e['second']) for e in errors}
    for file in sorted(out.glob('*.time')):
        match=re.fullmatch(r'(base|default|fast|ort|torch)-(.+)-(help|query|doc|bulk|length)-(\w+)-r(\d+)(-batch|-full)?',file.stem)
        if not match:continue
        eng,m,mode,layout,r,tag=match.groups()
        name=file.stem
        if mode=='length':r='0'
        base=f'base-{m}-{mode}-w4c8-r{r}'
        fast=f'fast-{m}-{mode}-w4c8-r{r}'
        for candidate in ([base,fast] if eng in ['ort','torch'] else [base]):
            if (candidate,name) in seen or candidate==name:continue
            if '--complete' not in sys.argv and not (lab/(candidate+'.bin')).exists():continue
            errors.append(compare(candidate,name));seen.add((candidate,name))
        if eng in ['torch','ort'] and mode=='help' and layout=='t4b1' and (lab/(fast+'.tokens')).exists():
            ref=json.loads((lab/(name+'-tokens.json')).read_bytes())
            for row in (lab/(fast+'.tokens')).read_text().splitlines():
                key,ids=row.split('\t')
                tokenchecks.append(dict(model=m,key=key,engine=eng,equal=ref[key]==list(map(int,ids.split(','))),tokens=len(ref[key])))
    ref={(x['model'],x['set'],x['lang'],x['group']):x for x in stats if x['pair']=='OO'}
    for x in stats:
        base=ref[x['model'],x['set'],x['lang'],x['group']]
        x['maxDrop']=max(base[k]-x[k] for k in ('r1','r5','r10','mrr','ndcg'))
        x['pass']=x['maxDrop']<=.0100000001 and (x['set']!='help' or x['r1']>=base['r1'])
    for x in errors:
        cross=x['first'].startswith('base-minilm-l6-v2-help') and x['second'].startswith('base-minilm-l6-v2-')
        bound=(.995 if 'q8_0' in x['second'] else .999) if cross else .99999
        x['pass']=x['mismatches']==0 and x['minCos']>=bound and (cross or x['maxAbs']<=1e-4)
    emit('retrieval',stats);emit('critical',events);emit('numeric',errors);emit('indexes',assets);emit('ids',tokenchecks)
    if '--complete' in sys.argv:
        text=io.StringIO(newline='')
        writer=csv.writer(text)
        writer.writerow(['first','second','id','tokens','truncated','dim','norm','maxAbs','mae','cosine'])
        writer.writerows(details)
        with zipfile.ZipFile(out/'components.zip','w') as z:
            z.writestr(zipfile.ZipInfo('components.csv'),text.getvalue().encode(),compress_type=zipfile.ZIP_DEFLATED)
    print('metrics',len(stats),'events',len(events),'vectors',sum(x['count'] for x in errors))
    for x in errors:
        if x['mismatches'] or x['maxAbs']>1e-4:print(x['first'],x['second'],x['mismatches'],x['maxAbs'],x['minCos'])
    print('different IDs',sum(not x['equal'] for x in tokenchecks))
    if '--check' in sys.argv:
        assert all(x['pass'] for x in errors) and all(x['equal'] for x in tokenchecks)
        assert all(x['pass'] for x in stats)
        if '--complete' in sys.argv:
            for r in range(3):
                for m in models:
                    for mode in ['query','doc']+(['bulk'] if m in models[:2] else []):
                        name=f'fast-{m}-{mode}-w4c8-r{r}'
                        assert (name.replace('fast-','base-',1),name) in seen,name
                        assert any(x['first']==name and x['second'].startswith(('ort-','torch-')) and x['count']=={'query':100,'doc':32,'bulk':1000}[mode] for x in errors),name
        assert len([x for x in stats if x['group']=='all' and x['pair']=='NN'])==4*(len(models)+len(gg))+14
        assert len(tokenchecks)==56*(9+5)
        for m in models+gg:
            for mode in ('query','help','length'):
                assert any(x['first']==f'base-{m}-{mode}-w4c8-r0' and x['second']==f'fast-{m}-{mode}-w4c8-r0' for x in errors),(m,mode)
if __name__=='__main__':main()
