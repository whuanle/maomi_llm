from quality import emit
from run import *
from statistics import median,mean
import re,math
def pct(seq,q=.95):
    return sorted(seq)[math.ceil(q*len(seq))-1] if seq else ''
def raw(p):return list(csv.DictReader(p.open(encoding='utf-8-sig')))
def describe(name,ls,tm,http=False):
    engine,model,mode,layout,r,tag=re.fullmatch(r'(\w+)-(.+)-(query|bulk|doc|multi|mixed|warm|length|help|qa-en|qa-zh)-(\w+)-r(\d+)(.*)',name).groups()
    data=[x for x in ls if x.get('status','200')=='200']
    n=len(data)
    if not n:print('zero successes',name)
    tok=sum(int(x['tokens']) for x in data)
    ms=float(tm['ms']);cpu=float(tm['cpu'])
    times=[float(x['ms']) if http else float(x['end'])-float(x['submit']) for x in data]
    scheduled=[float(x['scheduledMs']) for x in data] if http else times
    queues=[float(x['queue']) if http else float(x['start'])-float(x['submit']) for x in data if x.get('queue',0)!='']
    waits=[a-b for a,b in zip(times,queues)] if len(times)==len(queues) else []
    sizes={x['batchId']:int(x['batch']) for x in data if x.get('batchId')}
    budget=5000 if model.startswith('jev') else 500
    def bypart(k):return pct([times[i] for i,x in enumerate(data) if x.get('part')==k])
    return dict(layer='http' if http else 'api',engine=engine,model=model,mode=mode,layout=layout+tag,round=r,sent=len(ls),ok=n,
        retries=sum(int(x.get('retries') or 0) for x in ls),rejected=sum(x.get('status')=='429' for x in ls),expired=sum(x.get('status')=='504' for x in ls),transport=sum(x.get('status')=='0' for x in ls),errors=sum(x.get('status','200') not in ['200','429','504','0'] for x in ls),
        deadline=sum(a<=budget for a in scheduled)/len(ls),ms=ms,qps=n*1000/ms,tokens=tok,tps=tok*1000/ms,secPerMillion=1000*ms/tok if tok else '',
        p50=pct(times,.5),p95=pct(times),p99=pct(times,.99),queue50=pct(queues,.5),queue95=pct(queues),queue99=pct(queues,.99),
        work95=pct(waits),scheduled95=pct(scheduled),query95=bypart('query'),doc95=bypart('doc'),cpuPerVector=cpu/n if n else '',cores=cpu/ms,
        allocPerVector=float(tm['allocated'])/n if tm.get('allocated') and n else '',warm=tm.get('warmMs',''),hot=tm.get('hot',''),loaded=tm.get('loaded',''),sessions=tm.get('sessions',''),firstRss=tm.get('firstRss',''),
        alloc=tm.get('allocated',''),steady=tm.get('steady',''),peak=tm.get('peak',''),reserved=tm.get('high',tm.get('post',{}).get('peakControlledBytes','')),
        batch=mean(sizes.values()) if sizes else '',batches=len(sizes) if sizes else '',padding=sum(int(x.get('pad',0)) for x in data),first=tm.get('first',''),load=tm.get('loadMs',''),unloaded=tm.get('unloaded',''))
def summarize():
    rounds=[];lengths=[]
    for p in sorted(out.glob('*.time')):
        name=p.stem
        if name.startswith(('v1-','previous-','trial-','jevtrial-')) or name.endswith(('-check','-dev','-ab','-probe')):continue
        ls=raw(p.with_suffix('.csv'))
        row=describe(name,ls,raw(p)[0])
        rounds.append(row)
        if row['mode']=='length':
            for x in ls:lengths.append({k:row[k] for k in ['engine','model','layout','round']}|dict(requested=x['key'],tokens=x['tokens'],truncated=x['truncated'],runMs=float(x['end'])-float(x['start'])))
    for p in sorted(out.glob('http-*.json')):
        if p.stem.endswith('-probe'):continue
        rounds.append(describe(p.stem[5:],raw(p.with_suffix('.csv')),json.loads(p.read_bytes()),True))
    emit('rounds',rounds);emit('lengths',lengths)
    groups={}
    for x in rounds:
        keys=['layer','engine','model','mode','layout']
        groups.setdefault(tuple(x[k] for k in keys),[]).append(x)
    summary=[]
    for k,rs in groups.items():
        row=dict(zip(keys,k));row['rounds']=len(rs)
        for metric in list(rs[0])[6:]:
            vs=[float(x[metric]) for x in rs if x[metric]!='']
            row[metric]=median(vs) if vs else ''
            row[metric+'Min']=min(vs) if vs else ''
            row[metric+'Max']=max(vs) if vs else ''
        summary.append(row)
    emit('summary',summary)
    return summary
if __name__=='__main__':
    for x in summarize():
        if x['mode']=='query' and (x['layout']=='w4c8' or x['layer']=='http' and 'c8' in x['layout'] and '-tune' not in x['layout']):
            print(x['layer'],x['engine'],x['model'],x['rounds'],round(x['qps'],1),round(x['p95'] or 0,1),x['rejected'])
