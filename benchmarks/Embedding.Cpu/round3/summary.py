from pathlib import Path
import sys
root=Path(__file__).resolve().parent
sys.path.insert(0,str(root.parent/'round2'))
import summarize as s
s.here=s.quality.out=root
s.stats.out=root/'raw'
if 'unpack' in sys.argv:s.unpack()
rows=s.stats.summarize()
for x in rows:
    if x['mode'] in sys.argv:
        print(x['engine'],x['model'][:10],x['layout'],x['mode'],x['rounds'],*[round(v,2) for v in (x['qps'],x['p95'],x['query95'],x['doc95'],x['cores'],x['peak']) if v!=''])
if 'archive' in sys.argv:s.archive()
