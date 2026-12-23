"""Serial v4 FP32 tuning traces on real crops. Separate from timed tests."""
from run import A,B,run
from statistics import median
import csv,os,json,sys

def profile(engine,r=None,series="pair"):
    lines=[json.loads(x) for x in (A/'data/lines.jsonl').read_text(encoding='utf-8-sig').splitlines()]
    report=[]
    for group in ('wide','short'):
        dst=A/engine/(group if r is None else f"{group}-r{r}" if series=="pair" else f"{series}-{group}-r{r}")
        dst.mkdir(exist_ok=True)
        manifest=dst/'lines.jsonl'
        rows=[x.copy() for x in lines if x['split']=='warm' or (x['split']=='tune' and (x['width48']>=320)==(group=='wide'))]
        for x in rows:x['path']=str((A/'data'/x['path']).resolve())
        manifest.write_text(''.join(json.dumps(x)+'\n' for x in rows))
        os.environ['OCR_PROFILE']=str(dst)
        run(engine+('-trace-' if r is None else '-'+series+'-')+group,'crop',engine,1,cpus=(2,),data=manifest,r=r or 0)
        count=sum(x['split']=='tune' for x in rows)
        for row in (dst/'rec.tsv').read_text().splitlines():
            idx,label,hits,ms=row.split('\t')
            report.append([group,count,int(idx),label,int(hits),float(ms)*1000/count])
        print(group,count,*sorted([r[2:] for r in report if r[0]==group],key=lambda r:-r[-1])[:18],sep='\n')
    if r is not None:return report
    out=B/'fifth'
    out.mkdir(exist_ok=True)
    with (out/(engine+'.csv')).open('w',newline='') as f:
        w=csv.writer(f,lineterminator='\n')
        w.writerow(['group','lines','node','op','hits','usPerLine'])
        w.writerows(report)
def paired(last="f5finalp",output=B/"fifth"):
    engines=["f5profile",last]
    results=[]
    for r in range(3):
        for engine in engines[::1 if r!=1 else -1]:
            results.extend([[engine,r]+row for row in profile(engine,r,"pair" if last=="f5finalp" else "final")])
    with (output/'stages.csv').open('w',newline='') as f:
        w=csv.writer(f,lineterminator='\n')
        w.writerow(['engine','round','group','lines','node','op','hits','usPerLine'])
        w.writerows(results)
    for e in engines:
        for g in ('wide','short'):
            values=[r[-1] for r in results if r[0]==e and r[2]==g and r[4]==197]
            print(e,g,values,median(values))

if __name__=='__main__':
    if sys.argv[1]=='pair':paired()
    elif sys.argv[1]=='final':
        from fifth import FINAL
        paired('f5addrp',FINAL)
    else:profile(sys.argv[1])
