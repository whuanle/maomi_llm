"""ORT CPU, four concurrent requests with a shared session, one thread per Run."""
from reference import *
from concurrent.futures import ThreadPoolExecutor
def replay(m,mode,r,ref):
    name=f'ort-{m}-{mode}-w4t1b1-r{r}'
    if os.getenv('EMBED_RESUME')=='1' and (out/(name+'.time')).exists() and (lab/(name+'.bin')).exists():return
    data=read(m,mode,r)
    def one(item):
        k,text=item
        a=now()
        y,ids,tr=ref.infer([text])
        e=now()
        return [k,len(ids[0]),tr[0],(a-start)*1000,(a-start)*1000,(e-start)*1000,y.shape[1],0],y[0]
    with ThreadPoolExecutor(max_workers=4) as workers:
        start=now()
        list(workers.map(one,read(m,'warm')))
        cpu=time.process_time();start=now()
        rows,vecs=zip(*workers.map(one,data))
        elapsed=(now()-start)*1000;used=(time.process_time()-cpu)*1000
    rss,peak=working_set()
    np.array(vecs).astype('<f4').tofile(lab/(name+'.bin'))
    with (out/(name+'.csv')).open('w',newline='') as f:
        w=csv.writer(f);w.writerow('key,tokens,truncated,submit,start,end,dim,pad'.split(','));w.writerows(rows)
    (out/(name+'.time')).write_text(f'ms,cpu,steady,peak\n{elapsed},{used},{rss/2**20},{peak/2**20}\n')
    print(name,round(len(rows)*1000/elapsed,2),flush=True)
if __name__=='__main__':
    pin()
    for m in models[:6]:
        ref=Reference(m,'ort',1)
        for r in range(3):
            for mode in (['doc','query'] if r==1 else ['query','doc']):replay(m,mode,r,ref)
        del ref
