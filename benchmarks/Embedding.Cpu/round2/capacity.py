from http2 import *
for r in (1,2):
    for m in models[4:]:test('new',[m],[('query',8,r)])
for m,rate in zip(models[:2],[300,600]):
    name=f'http-fast-{m}-query-w4b8t4p1c64-r0-minute'
    if not (raw/(name+'.json')).exists():
        asyncio.run(service.bench('fast',[m],[('query',64,0)],4,8,4,rate=rate,tag='-minute',
            web_override=exp/'new-web'/'Maomi.LLM.Web.dll'))
    rows=list(csv.DictReader((raw/(name+'.csv')).open()))
    assert len(rows)==rate*60
    for i in range(6):
        sample=rows[i*rate*10:(i+1)*rate*10]
        print(m,i,sum(x['status']=='200' for x in sample),flush=True)
