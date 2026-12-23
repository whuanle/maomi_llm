"""Independent dual-session retest. Record pre-run CPU use, keep every result."""
from bench import *
import psutil

def confirm():
    observations=[]
    rows=[]
    for r in range(5,9):
        for d in (('rctw','total') if r%2 else ('total','rctw')):
            order=['base','final'] if r in (5,8) else ['final','base']
            for key in order:
                folder=ROOT/'paired'/d/f'{key}-2-4-{r}'
                sample=folder/'load.json'
                if not sample.exists():
                    assert not (folder/'summary.json').exists()
                    folder.mkdir(parents=True,exist_ok=True)
                    samples=[]
                    for attempt in range(5):
                        pct=psutil.cpu_percent(interval=.5,percpu=True)
                        samples.append([pct[i] for i in CORES])
                        if max(samples[-1])<25:break
                    sample.write_text(json.dumps(samples))
                samples=json.loads(sample.read_bytes())
                x=run('paired',d,key,2,r)
                x.update(loadBefore=sum(samples[-1])/4,loadMax=max(samples[-1]))
                rows.append(x)
                save('paired',rows)
            by={x['key']:x for x in rows[-2:]}
            before,after=by['base'],by['final']
            observations.append(dict(dataset=d,round=r,first=order[0],p95Old=before['p95'],p95New=after['p95'],
                changeMs=after['p95']-before['p95'],rateOld=before['rate'],rateNew=after['rate'],
                coresOld=before['cores'],coresNew=after['cores']))
            save('pairs',observations)

if __name__=='__main__':confirm()
