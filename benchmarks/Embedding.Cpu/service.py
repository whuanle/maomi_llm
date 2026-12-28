"""Loopback client. Start only after prepare.py. Use --probe only for initial admission checks."""
from run import *
import math, asyncio, aiohttp, psutil, secrets, numpy as np
from time import perf_counter as now
addr='http://127.0.0.1:18576'
def oracle(m,mode,r):
    stem=f'base-{m}-{mode}-w4c8-r0'  # same distinct keys, shuffled order
    logs=list(csv.DictReader((out/(stem+'.csv')).open()))
    vec=np.fromfile(lab/(stem+'.bin'),'<f4').reshape(len(logs),-1)
    return {x['key']:(v,int(x['tokens']),int(x['truncated']=='True')) for x,v in zip(logs,vec)}
async def bench(ver,ids,tests,w=4,b=8,t=1,packed=1,queue=32,expiry=5000,probe=False,rate=0,mask=(0,2,4,6),tag='',web_override=None,doc_clients=0):
    import socket
    with socket.socket() as sock:sock.bind(('127.0.0.1',18576))
    key=secrets.token_hex(24)
    settings=dict(CPU=len(mask),WORKERS=w,BATCH=b,BERT_THREADS=t,PACKED=packed,QUEUE=queue,QUEUE_MS=expiry,MEMORY_MIB=6144 if any(m.startswith('jev') for m in ids) else 2048)
    env=os.environ|{'MAOMI_DATA':str(lab),'MAOMI_ADMIN_KEY':key,'ASPNETCORE_URLS':addr,'Logging__LogLevel__Default':'Warning','DOTNET_PROCESSOR_COUNT':str(len(mask)),'DOTNET_TieredCompilation':'0'}|{'MAOMI_EMBEDDING_'+k:str(v) for k,v in settings.items()}
    web=web_override or Path(os.getenv('EMBED_BASE','G:/maomi-embedding-base') if ver=='base' else '../..')/'src/Maomi.LLM.Web/bin/Release/net11.0/Maomi.LLM.Web.dll'
    log=(lab/'server.log').open('ab')
    proc=subprocess.Popen([sys.executable,'ort_server.py',ids[0]] if ver=='ort' else ['dotnet',web],env=env,stdout=log,stderr=log)
    p=psutil.Process(proc.pid);p.cpu_affinity(list(mask))
    try:
        async with aiohttp.ClientSession(addr,headers={'Authorization':'Bearer '+key},timeout=aiohttp.ClientTimeout(total=45),trust_env=False) as s:
            async def state():
                async with s.get('/admin/models') as rsp:return {x['id']:x for x in await rsp.json()}
            async def cap():
                if ver in ('base','ort'):return {}
                async with s.get('/admin/embeddings/capacity') as rsp:return await rsp.json()
            async def change(m,enable):
                if ver=='ort':return
                expect='active' if enable else 'local'
                current=(await state())[m]['state']
                if current==expect:return
                assert current in ['local','active'],(m,current)
                async with s.post('/admin/models/'+m+('/enable' if enable else '/disable')) as rsp:assert rsp.status==202,rsp.status
                for _ in range(500):
                    x=(await state())[m]
                    if x['state']==expect:return
                    if x['state']=='failed':raise RuntimeError(x)
                    await asyncio.sleep(.05)
                raise TimeoutError(m)
            for _ in range(600):
                try:
                    await state();break
                except aiohttp.ClientConnectorError:
                    if proc.poll()!=None:raise RuntimeError('server.log')
                    await asyncio.sleep(.05)
            for m in ids:
                await change(m,True)
                for k,x in read(m,'warm')[:3 if m.startswith('jev') else 10]:
                    for attempt in range(5):
                        async with s.post('/v1/embeddings',json={'model':m,'input':x}) as rsp:
                            if rsp.status==504 and attempt<4:continue  # JIT on deliberately short expiry
                            if rsp.status!=200:raise RuntimeError((rsp.status,await rsp.text()))
                            await rsp.read()
                            break
            assert {m for m,x in (await state()).items() if x['state']=='active'}==set(ids)
            for mode,c,r in tests:
                name=f'http-{ver}-{ids[0]}-{mode}-w{w}b{b}t{t}p{packed}c{c}-r{r}'+tag
                items=[];expected={}
                for j,m in enumerate(ids):
                    for part in (['query','doc'] if mode=='mixed' else ['query' if mode=='multi' else mode]):
                        if not probe:expected[m,part]=oracle(m,part,r)
                        items.extend((m,part,k,x) for k,x in read(m,part,r)[j::len(ids)])
                if mode=='mixed':random.Random(123+r).shuffle(items)
                if probe:items=items[:48]
                if rate and tag.startswith('-soak'):items=items*20
                if tag in ('-steady','-minute'):
                    duration=60 if tag=='-minute' else 20
                    assert rate>0 and rate*duration%len(items)==0
                    items=items*(rate*duration//len(items))
                if tag.startswith('-repeat'):items=[items[0]]*100
                if tag.startswith('-template'):items=[items[0] if i%2==0 else item for i,item in enumerate(items)]
                sem=asyncio.Semaphore(c)
                # Independent background producer. Query permits are never held by documents.
                docs=asyncio.Semaphore(doc_clients) if doc_clients else sem
                async def request(i,m,part,k,x):
                    scheduled=start+i/rate if rate else 0
                    if rate:await asyncio.sleep(max(0,scheduled-now()))
                    async with (docs if part=='doc' else sem):
                        begin=now();why=''
                        try:
                            retries=0
                            while True:
                                async with s.post('/v1/embeddings',json={'model':m,'input':x}) as rsp:
                                    body=await rsp.read();finish=now()
                                    h=rsp.headers;status=rsp.status
                                if status!=429 or tag!='-retry' or retries>=3:break
                                retries+=1
                                await asyncio.sleep(.005*2**(retries-1))
                        except (asyncio.TimeoutError,aiohttp.ClientError) as exc:
                            why='timeout' if isinstance(exc,asyncio.TimeoutError) else 'network'
                            status=0;finish=now();h={}
                        error=None;tokens=0;dim=0
                        if status==200:
                            obj=json.loads(body)
                            vec=np.asarray(obj['vector']);dim=len(vec)
                            assert obj['model']==m and abs(np.linalg.norm(vec)-1)<1e-4
                            if not probe:
                                gold,tokens,truncated=expected[m,part][k]
                                assert gold.shape==vec.shape
                                error=float(np.max(np.abs(gold-vec)))
                                assert error<1e-4,(m,k,error)
                                if ver=='fast':assert int(h['X-Maomi-Truncated'])==truncated
                                if ver!='base':assert int(h['X-Maomi-Tokens'])==tokens
                        return dict(finishedMs=(finish-start)*1000,i=i,key=k,model=m,part=part,status=status,ms=(finish-begin)*1000,scheduledMs=(finish-(scheduled or begin))*1000,queue=h.get('X-Maomi-Queue-Ms',''),batch=h.get('X-Maomi-Batch-Size',''),batchId=h.get('X-Maomi-Batch-Id',''),tokens=tokens,dim=dim,error=error,reason=why,retries=retries)
                def cpu():
                    u=p.cpu_times();return u.user+u.system
                samples=[]
                async def sample():
                    while True:
                        samples.append(p.memory_info().rss)
                        await asyncio.sleep(.02)
                sampler=asyncio.create_task(sample())
                prior=await cap();used=cpu();start=now()
                if tag in ('-steady','-minute'):
                    # Drive the clock from a dedicated producer. Never spawn a full
                    # window of sleeping tasks before the first request can arrive.
                    pending=[]
                    for i,item in enumerate(items):
                        await asyncio.sleep(max(0,start+i/rate-now()))
                        pending.append(asyncio.create_task(request(i,*item)))
                    rows=await asyncio.gather(*pending)
                else:rows=await asyncio.gather(*(request(i,*x) for i,x in enumerate(items)))
                dt=now()-start;used=cpu()-used;sampler.cancel()
                success=sum(a['status']==200 for a in rows)
                print(name,success,len(rows),round(success/dt,2),flush=True)
                with (out/(name+'.csv')).open('w',newline='') as f:
                    writer=csv.DictWriter(f,fieldnames=rows[0]);writer.writeheader();writer.writerows(rows)
                save(out/(name+'.json'),dict(settings=settings,rate=rate,mask=mask,ms=dt*1000,cpu=used*1000,peak=max(samples)/2**20,steady=p.memory_info().rss/2**20,pre=prior,post=await cap()))
            for m in ids:await change(m,False)
    finally:
        proc.terminate();proc.wait();log.close()
if __name__=='__main__':
    psutil.Process().cpu_affinity([12,13,14,15])
    if '--probe' in sys.argv:asyncio.run(bench('base',models[:1],[('query',c,0) for c in (1,8,32)],probe=True,mask=(8,10),tag='-probe'))
