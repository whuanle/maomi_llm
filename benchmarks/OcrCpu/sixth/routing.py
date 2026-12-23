"""Offline sensitivity analysis. No new calls. Never interpret as measured hybrid latency."""
from report import quality,save
from bench import ROOT,read,sets
def main():
    out=[]
    for d in sets:
        base=ROOT/d
        truth={x['id']:x for x in read(base/'http.jsonl') if x['split']=='test'}
        ctc={x['id']:x for x in read(base/'runs/crop-maomi-0/rows.jsonl')}
        local=read(base/'runs/http-maomi-0/rows.jsonl')
        vl=read(base/'runs/http-llama-0/rows.jsonl')
        assert [x['id'] for x in vl]==[x['id'] for x in local]==list(truth)
        assert all(ctc[x['id']]['text']==x['text'] and x['error'] is None for x in local)
        assert all(x['error'] is None for x in vl)
        for threshold in [0,.5,.8,.9,1.01]:
            routed=[x for x in vl if ctc[x['id']]['confidence']<threshold]
            results=[x if ctc[x['id']]['confidence']<threshold else ctc[x['id']] for x in vl]
            fixed=lost=0
            for x in routed:
                a=ctc[x['id']]['text']==truth[x['id']]['text']
                b=x['text']==truth[x['id']]['text']
                fixed+=int(b and not a)
                lost+=int(a and not b)
            out.append(dict(dataset=d,threshold=threshold,n=len(results),routed=len(routed),corrected=fixed,
                lost=lost,**quality(truth,results)))
    save('routing',out)
if __name__=='__main__':main()
