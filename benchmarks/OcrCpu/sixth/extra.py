"""Paired follow-up on memory and detection. Run separately after bench.py."""
from bench import ROOT,read,execute,order,host,DOT,CORES,A,R,B,M,sets,ENGINES
from report import stats,save,signature
import json

def repeat():
    for d in sets:
        base=ROOT/d
        for r in range(3):
            p=order(base/'pages.jsonl',r)
            for e in ENGINES[r:]+ENGINES[:r]:
                host(d,'pixels',e,r)
            for mode in (['reuse','ov2'] if r!=1 else ['ov2','reuse']):
                dst=base/'extra'/f'{mode}-{r}'
                if mode=='reuse':
                    execute(dst,['dotnet',A/'f5addr/Runner.dll','page',p,'test',dst,M/'v4.gguf',M/'det.onnx',4,True,'v4'],
                            dict(DOT,OCR_REUSE_RGB='1'),CORES)
                    assert json.loads((dst/'summary.json').read_bytes())['reuseRgb']
                    old=read(base/'runs'/f'page-maomi-{r}'/'rows.jsonl')
                    new=read(dst/'rows.jsonl')
                    assert [(x['id'],x['boxes']) for x in old]==[(x['id'],x['boxes']) for x in new]
                else:
                    execute(dst,[R/'venv/Scripts/python.exe',B/'reference/run.py','--engine','ov','--ov-static',
                        '--manifest',order(base/'det/manifest.jsonl',r),'--model',M/'det.onnx','--out',dst,'--cpus','2,4,6,8',
                        '--round',r,'--workers',2,'--threads',2,'--reuse'],{},CORES)
def tables():
    out=[]
    for d in sets:
        base=ROOT/d
        for r in range(3):
            for t,e,folder in [('page','maomi-reuse',base/'extra'/f'reuse-{r}'),
                               ('det','ov-2x2',base/'extra'/f'ov2-{r}')]+[
                               ('pixels',e,base/'runs'/f'pixels-{e}-{r}') for e in ENGINES]:
                rows,x=stats(d,t,e,r,folder)
                ref=read(base/'runs'/f'{"det" if t=="det" else "page"}-maomi-{r}'/'rows.jsonl')
                assert [v['id'] for v in ref]==[v['id'] for v in rows]
                if t=='pixels':
                    for m,n in zip(rows,ref):
                        assert [a[0] for a in signature(m)]==[a[0] for a in signature(n)],(d,r,e,m['id'])
                out.append(x)
    save('extra',out)

if __name__=='__main__':
    repeat()
    tables()
