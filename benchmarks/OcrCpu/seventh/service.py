"""Serial loopback page benchmarks with eight callers and four CPU permits."""
import csv, sys, os, json, subprocess
from bench import A,B,M,ROOT,DATA,SETS,read
sys.path.insert(0,str((B/'http').resolve()))
from verify import verify

def main(long=False):
    out=ROOT/'service'
    dll=out/'app/OcrHttp.dll'
    if not dll.exists():
        subprocess.run(['dotnet','build',B/'http','-c','Release','-p:NuGetAudit=false','-o',dll.parent],check=True)
    results=[]
    cycles=8 if long else 1
    for r in range(1 if long else 3):
        for d in (['total'] if long else SETS):
            ref=read(DATA/d/'runs/page-maomi-0/rows.jsonl')
            boxes={x['id']:[{k:b[k] for k in ('x','y','width','height','score')} for b in x['boxes']] for x in ref}
            lines={x['id']:[(b['text'],b['confidence']) for b in x['boxes']] for x in ref}
            for key in (('f7final','f5addr') if r==1 else ('f5addr','f7final')):
                if long and key!='f7final':continue
                app=dll if key=='f7final' else A/'http/f5addr/OcrHttp.dll'
                dest=out/('sustained' if long else f'{d}-{key}-{r}')
                if not (dest/'summary.json').exists():
                    subprocess.run([sys.executable,B/'http/run.py','--mode','v4','--threads','1','--clients','8',
                        '--pages','4','--cycles',str(cycles),'--manifest',DATA/d/'pages.jsonl','--round',str(r),'--det',M/'det.onnx',
                        '--v4',M/'v4.gguf','--dll',app,'--out',dest],check=True,
                        env={**os.environ,'DOTNET_ReadyToRun':'0','OCR_REUSE_RGB':'1'})
                stats=verify(dest,boxes,lines,0)
                assert stats['success']==stats['requests']==len(ref)*cycles
                end=json.loads((dest/'summary.json').read_bytes())['after']
                assert end['reuseRgb'] and not (end['queued'] or end['active'] or end['pixels']['current']
                    or end['permits']['current'] or end['rgbInUse'])
                results.append(dict(dataset=d,engine=key,**stats))
    with (out/('sustained.csv' if long else 'http.csv')).open('w',encoding='utf8',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(results[0]),lineterminator='\n')
        writer.writeheader()
        writer.writerows(results)

if __name__=='__main__':main('--long' in sys.argv)
