"""Serial replay. Preserve the inherited baseline binary before modifying the packages."""
import sys
from run import run, A
def main(before,after):
    for r in range(3):
        for engine in ([before,after] if r!=1 else [after,before]):
            for mode in ('crop','page','rec-net'):
                run('results',mode,engine+('-net' if mode=='rec-net' else ''),4,1,r,'test')
        for mode in ('det-net','pixels'):
            run('results',mode,before,4,1,r,'test')
    for e in (before,after):
        run('numerics','rec-net',e+'-net',dump=True)
    run('numerics','det-net',before,dump=True)
    for i,cpus in [('one',[2]),('all',None)]:
        if not cpus:
            import psutil
            cpus=psutil.Process().cpu_affinity()
        for r in range(3):
            for e in ([before,after] if r!=1 else [after,before]):
                run(i,'crop',e,len(cpus),1,r,'test',cpus)
    for e in (before,after):
        run('strict','crop',e,4,1,0,'test',fp=False)
    for name in ['detection','mobile','edges']:
        run(name,'pixels' if name=='detection' else 'page',after,4,1,0,'test',data=A/'data'/f'{name}.jsonl')
if __name__=='__main__': main(*sys.argv[1:])
