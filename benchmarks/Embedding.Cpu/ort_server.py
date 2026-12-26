"""Loopback comparison adapter. HTTP only, no result reuse."""
import asyncio,os,sys,hmac,time
from aiohttp import web
from reference import Reference
from concurrent.futures import ThreadPoolExecutor
from itertools import count
workers=int(os.environ['MAOMI_EMBEDDING_WORKERS'])
t=int(os.environ['MAOMI_EMBEDDING_BERT_THREADS'])
batch=int(os.environ['MAOMI_EMBEDDING_BATCH'])
model=sys.argv[1]
queue=asyncio.Queue(32)
executor=ThreadPoolExecutor(max_workers=workers)
counter=count()
key='Bearer '+os.environ['MAOMI_ADMIN_KEY']
async def worker(net):
    while True:
        first=await queue.get()
        group=[first]
        while len(group)<batch and not queue.empty():group.append(queue.get_nowait())
        tick=time.perf_counter()
        try:
            out,seq,tr=await asyncio.get_running_loop().run_in_executor(executor,net.infer,[x[0] for x in group])
            bid=next(counter)
            for j,(_,f,s) in enumerate(group):
                if f.done():continue
                f.set_result(web.json_response(dict(model=model,vector=out[j].tolist()),headers={
                    'X-Maomi-Queue-Ms':str((tick-s)*1000),'X-Maomi-Batch-Id':str(bid),
                    'X-Maomi-Batch-Size':str(len(group)),'X-Maomi-Tokens':str(len(seq[j]))}))
        except Exception as exc:
            for _,f,_ in group:
                if not f.done():f.set_exception(exc)
async def handle(request):
    if not hmac.compare_digest(request.headers.get('Authorization',''),key):raise web.HTTPUnauthorized()
    if request.method=='GET':return web.json_response([dict(id=model,state='active')])
    obj=await request.json()
    if obj['model']!=model:raise web.HTTPNotFound()
    if queue.full():raise web.HTTPTooManyRequests()
    future=asyncio.get_running_loop().create_future()
    queue.put_nowait((obj['input'],future,time.perf_counter()))
    return await future
async def start(app):
    ref=Reference(model,'ort',t)
    app['jobs']=[asyncio.create_task(worker(ref)) for _ in range(workers)]
app=web.Application()
app.router.add_get('/admin/models',handle)
app.router.add_post('/v1/embeddings',handle)
app.on_startup.append(start)
web.run_app(app,host='127.0.0.1',port=18576,access_log=None)
