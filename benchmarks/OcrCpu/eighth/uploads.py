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
def hosts():
    # Only swap the Tiny DLL in fresh benchmark copies, never in product output.
    import shutil
    model='Maomi.LLM.Runtime.Ocr.PpOcrV6.Tiny.Det.Fp32.dll'
    for name,project,out,sub in [('web','src/Maomi.LLM.Web','--artifacts-path','bin/Maomi.LLM.Web/release'),
                                 ('doc',B/'http','-o','')]:
        target=ROOT/('current-'+name)
        subprocess.run(['dotnet','build',project,'-c','Release','-p:NuGetAudit=false',out,target],check=True)
        copy=ROOT/name/sub
        shutil.copytree(target/sub,copy,dirs_exist_ok=True)
        assert (copy/model).is_file()
        shutil.copyfile(ROOT/'base'/model,copy/model)

def test(name):
    results=[]
    long=name=='long'
    for r in range(1 if long else 3):
        for d in (['total'] if long else ['rctw','total']):
            for key in (['raw','json'] if r==1 else ['json','raw']):
                results.append(launch(name,d,key,r,8 if long else 1,name=='webtest'))
                save(name,results)
def combined():
    # Recheck the product build with all changes enabled, fresh processes.
    for name,web,path in [('combined-web',True,'current-web/bin/Maomi.LLM.Web/release/Maomi.LLM.Web.dll'),
                          ('combined-doc',False,'current-doc/OcrHttp.dll')]:
        rows=[]
        for r in range(3):
            for d in ('rctw','total'):
                rows.append(launch(name,d,'raw',r,web=web,app=ROOT/path))
                save(name,rows)


if __name__=='__main__':
    for mode in sys.argv[1:]:
        if mode=='hosts':hosts()
        elif mode=='combined':combined()
        elif mode=='extended':
            save('extended',[launch(mode,'total','raw',0,16,app=ROOT/'current-doc/OcrHttp.dll')])
        elif mode in ('document','webtest','long'):test(mode)
        else:raise ValueError(mode)
