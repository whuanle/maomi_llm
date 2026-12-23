"""Group by unpadded crop width at height 48, without consulting predictions."""
import math
from statistics import mean,median
from bench import ROOT,read,sets,ENGINES
from report import save,quality

def main():
    out=[]
    for d in sets:
        base=ROOT/d
        truth={x['id']:x for x in read(base/'lines.jsonl') if x['split']=='test'}
        def width(x):
            v=truth[x['id']]
            return math.ceil(v['width']*48/v['height'])
        for e in ENGINES:
            runs=[read(base/'runs'/f'crop-{e}-{r}/rows.jsonl') for r in range(3)]
            for a,b in [(1,96),(97,192),(193,320),(321,10000000)]:
                parts=[[x for x in run if a<=width(x)<=b] for run in runs]
                if not parts[0]:continue
                out.append(dict(dataset=d,engine=e,min_width=a,n=len(parts[0]),
                    mean_ms=median(mean(x['ms'] for x in p) for p in parts),**quality(truth,parts[0])))
    save('width',out)
if __name__=='__main__':main()
