"""One benchmark at a time. Each timed native run starts a new process."""
from service import *
import traceback
def attempt(*args,**opts):
    try:execute(*args,**opts)
    except Exception:traceback.print_exc()
def native():
    for r in range(3):
        for i,m in enumerate(models):
            if r and i>=4:continue
            for v in (['fast','base'] if r==1 else ['base','fast']):
                for mode in ['query','doc']:
                    attempt(m,mode,v,r=r)
                    if i<4 and v=='fast' and (i<3 or mode=='query'):
                        if i<3:attempt(m,mode,v,w=1,c=8,r=r,flags=['batch'],tag='-batch')
                        if mode=='query':attempt(m,mode,v,w=1,c=1,r=r)
                    if i<4 and v=='base' and mode=='query':attempt(m,mode,v,w=1,c=1,r=r)
    for i,m in enumerate(models+gg):
        attempt(m,'help','fast',flags=['tokens'])
        attempt(m,'help','default')
        if m in gg:
            for v in ['base','fast']:attempt(m,'query',v)
def lengths():
    for m in models+gg:
        for v in ['base','fast']:attempt(m,'length',v)
def sweep():
    for m in models[:4]:
        for w,b,t in [(1,1,4),(2,1,2),(4,1,1),(1,8,4),(2,8,2),(4,8,1),(4,8,4)]:
            asyncio.run(bench('fast',[m],[('query',8,0)],w,b,t,tag='-tune'))
def choice(i):return 4,8,4
if __name__=='__main__':
    psutil.Process().cpu_affinity([12,13,14,15])
    for arg in sys.argv[1:]:
        if arg=='qa':quality('fast')
        else:{'native':native,'lengths':lengths,'sweep':sweep}[arg]()
