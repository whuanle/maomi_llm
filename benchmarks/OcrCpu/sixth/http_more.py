"""Repeat serial HTTP on the same images with a changed order and new server each time."""
from bench import ROOT,B,sets,DOT,TORCH,order,execute,sys,CORES,read
from report import quality,stats,save
import json
def run_all(extra):
    engines=['maomi','ov','torch',*extra]
    data=[]
    for d in sets:
        base=ROOT/d
        truth={x['id']:x for x in read(base/'http.jsonl') if x['split']=='test'}
        for r in range(3):
            manifest=base/'http.jsonl' if r==0 else order(base/'http.jsonl',r)
            for e in engines[r:]+engines[:r]:
                dst=base/'runs'/f'http-{e}-{r}'
                args=[sys.executable,B/'sixth/llama.py','--manifest',manifest,'--out',dst]
                if e=='maomi':args+=['--maomi']
                if e=='compact':args+=['--compact']
                if e in ['ov','torch']:args+=['--reference',e]
                execute(dst,args,{**DOT,**(TORCH if e=='torch' else {})},CORES)
                rows,values=stats(d,'http',e,r,dst)
                assert [x['id'] for x in rows]==[x['id'] for x in read(manifest) if x['split']=='test']
                assert all(x['input_sha256']==truth[x['id']]['sha256'] for x in rows)
                summary=json.loads((dst/'summary.json').read_bytes())
                data.append(dict(**values,**quality(truth,rows),**{k:summary[k] for k in
                    ['prompt_tokens','generated_tokens','cached_tokens','prompt_ms','generated_ms','truncated']}))
                save('http-repeated',data)
if __name__=='__main__':run_all(sys.argv[1:] or ['llama'])
