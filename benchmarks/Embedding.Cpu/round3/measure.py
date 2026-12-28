"""Run independently on CPU 0,2,4,6. See README.md for preparation."""
from pathlib import Path
import os,sys,asyncio
here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parent/'round2'))
os.environ['EMBED_R2']=os.getenv('EMBED_R3','G:/embed-r3')
import bench
from bench import exp,models,run,quality,service,base,psutil
import matrix2
import http2
raw=here/'raw'
raw.mkdir(exist_ok=True)
bench.raw=matrix2.raw=http2.raw=run.out=quality.out=service.out=raw
os.environ['EMBED_RESUME']='1'

def schedule():
    for r,order in enumerate(((4,2,1),(1,4,2),(2,1,4))):
        for m in models[:4]:
            for n in order:
                os.environ['MAOMI_EMBEDDING_LONG_WORKERS']=str(n)
                http2.test('sched',[m],[('mixed',c,r) for c in (8,32)]+[('doc',8,r)],f'-l{n}')

if __name__=='__main__':
    if 'schedule' in sys.argv:schedule()
