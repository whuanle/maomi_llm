from bench import *
import asyncio
psutil.Process().cpu_affinity([13,14,15])
def order(r,ref=False):
    return ([['old','new','ort'],['ort','new','old'],['new','ort','old']][r] if ref else (['new','old'] if r==1 else ['old','new']))
def native(ids):
    for i in ids:
        m=models[i]
        for r in range(3):
            for v in order(r,i<6):
                if v=='ort':
                    import parallel_reference as pr
                    import reference
                    reference.lab=base
                    pr.lab=exp
                    pr.out=raw
                    psutil.Process().cpu_affinity([0,2,4,6])
                    ref=pr.Reference(m,'ort',1)
                    for mode in ['query','doc']:pr.replay(m,mode,r,ref)
                    del ref
                    psutil.Process().cpu_affinity([13,14,15])
                else:
                    for mode in ['query','doc']:api(m,mode,v,r)
                    if i<4:api(m,'query',v,r,1,1)
            for mode in ['query','doc']:
                a=api(m,mode,'new',r)
                print('checked',check(a,api(m,mode,'old',r)))
                if i<6:print('ort',check(a,f'ort-{m}-{mode}-w4t1b1-r{r}'))
if __name__=='__main__':
    os.environ['EMBED_RESUME']='1'
    for group in sys.argv[1:]:
        if group=='primary':native(range(4))
        if group=='more':native(range(4,10))
        if group=='jev':native([10,11])

