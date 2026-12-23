"""Single-core measured node totals on the frozen dataset samples. Never use instrumented rates."""
from bench import ROOT, A, M, sets, DOT, execute, subset
from report import save
def profile():
    out=[]
    for d in sets:
        base=ROOT/d
        for task,n,src in [('crop',160,'lines'),('pixels',40,'pages')]:
            dst=base/'profiles'/task
            dst.mkdir(parents=True,exist_ok=True)
            manifest=dst/'sample.jsonl'
            subset(base/(src+'.jsonl'),manifest,n)
            execute(dst,['dotnet',A/'f5addrp/Runner.dll',task,manifest,'test',dst,M/'v4.gguf',M/'det.onnx',1,True,'v4'],
                dict(DOT,OCR_PROFILE=str(dst),DOTNET_PROCESSOR_COUNT='1'),[2])
            for path in dst.glob('*.tsv'):
                for row in path.read_text().splitlines():
                    idx,label,hits,ms=row.split('\t')
                    out.append(dict(dataset=d,task=task,group=path.stem,node=idx,operation=label,
                                    count=n,hits=int(hits),us_per_sample=float(ms)*1000/n))
    save('profile',out)
    for d in sets:
        for k in ['det','rec','detstage']:
            top=sorted([x for x in out if x['dataset']==d and x['group']==k],key=lambda x:-x['us_per_sample'])
            print(d,k,[(x['node'],x['operation'],round(x['us_per_sample'])) for x in top[:6]])
if __name__=='__main__':profile()
