"""Additional controlled runs. Execute after follow.py in the same order as the arguments."""
from run import *
if 'single' in sys.argv:from follow import *
def singles():
    for r in range(3):
        for m in models[:4]:
            for v in (['fast','base'] if r==1 else ['base','fast']):
                execute(m,'length',v,1,1,r)
    for m in models[:2]:
        for r in range(3):
            test('fast',[m],[('query',8,r)],4,1,4,tag='-latency')
        for tag in ['-repeat','-template']:
            test('fast',[m],[('query',8,0)],4,8,4,tag=tag)
        test('fast',[m],[('query',64,0)],4,8,4,queue=4,tag='-retry')
def bulk():
    from reference import Reference,test as measure,pin
    pin()
    for m in models[:2]:
        for r in range(3):
            for v in (['fast','ort','base'] if r==1 else ['base','ort','fast']):
                if v=='ort':
                    ref=Reference(m,'ort',4)
                    measure(ref,'bulk',1,r)
                    del ref
                else:execute(m,'bulk',v,r=r)
def more(engine,idx):
    from reference import Reference,test as measure,pin
    pin()
    for i in idx:
        m=models[i]
        ref=Reference(m,engine,4)
        for r in (range(3) if i>=10 else [1,2]):
            for mode in ('query','doc'):
                for b in ([8,1] if r==1 else [1,8]):
                    if i>=10 and mode=='doc' and b==8:continue
                    measure(ref,mode,b,r,tag='-full' if i>=10 else '')
        del ref
if __name__=='__main__':
    if 'single' in sys.argv:psutil.Process().cpu_affinity([8,9,10,11])
    for a in sys.argv[1:]:
        {'single':singles,'bulk':bulk,'ort':lambda:more('ort',[4,5]),'other':lambda:more('torch',[6,7,10,11]),'modern':lambda:more('torch',[8,9]),'bert':lambda:more('torch',[4,5])}[a]()
