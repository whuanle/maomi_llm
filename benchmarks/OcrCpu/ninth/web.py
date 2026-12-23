"""Compare identical JSON responses to binary and JSON requests. Run serially."""
from bench import *
import os
sys.path.insert(0,str((B/'http').resolve()))
from verify import verify

def launch(name,d,key,r,cycles=1,web=False,clients=8,app=None):
    dll=app or ROOT/('web/bin/Maomi.LLM.Web/release/Maomi.LLM.Web.dll' if web else 'doc/OcrHttp.dll')
    dest=ROOT/name/d/f'{key}-{r}'
    if not (dest/'summary.json').exists():
        args=[sys.executable,B/'http/run.py','--mode','detect' if web else 'v4','--threads','4' if web else '1','--clients',str(clients),
             '--cycles',str(cycles),'--manifest',DATA/d/'pages.jsonl','--round',str(r),'--det',M/'det.onnx',
             '--v4',M/'v4.gguf','--dll',dll,'--out',dest]
        if not web:args+=['--pages','4']
        if key=='raw':args+=['--binary']
        subprocess.run(args,check=True,env={**os.environ,'DOTNET_ReadyToRun':'0','OCR_REUSE_RGB':'1',
            'MAOMI_OCR_TINY_REUSE_RGB':'1','MAOMI_OCR_TINY_SESSIONS':'4'})
    ref=read(DATA/d/'runs/page-maomi-0/rows.jsonl')
    boxes={x['id']:[{k:b[k] for k in ('x','y','width','height','score')} for b in x['boxes']] for x in ref}
    lines={x['id']:[(b['text'],b['confidence']) for b in x['boxes']] for x in ref}
    stats=verify(dest,boxes,lines,0)
    assert stats['success']==stats['requests']==len(ref)*cycles
    s=json.loads((dest/'summary.json').read_bytes())
    if not web:
        end=s['after']
        assert end['reuseRgb'] and not (end['queued'] or end['active'] or end['pixels']['current']
             or end['permits']['current'] or end['rgbInUse'])
        stats['gen2']=end['collections'][2]-s['before']['collections'][2]
    rows=read(dest/'requests.jsonl')
    stats['payload']=sum(x['uploadBytes'] for x in rows)
    return dict(dataset=d,upload=key,**stats)

def main():
    # Check the shipping path under load. Its dispatcher grants either one
    # or all cores, independently of the pure two-session latency experiment.
    subprocess.run(['dotnet','build','src/Maomi.LLM.Web','-c','Release','-p:NuGetAudit=false',
                    '--artifacts-path',ROOT/'web'],check=True)
    rows=[]
    for r in range(3):
        for d in ('rctw','total'):
            rows.append(launch('service',d,'raw',r,web=True))
            save('service',rows)

if __name__=='__main__':main()
