"""Add an isolated replication block after platform compilation. Keep the initial block unchanged."""
from http2 import test,order
from bench import *
psutil.Process().cpu_affinity([13,14,15])
for r in range(3):
    for m in models[:4]:
        versions=order(r,True)
        if m!=models[3]:versions.insert(r,'greedy')
        for v in versions:
            os.environ['MAOMI_EMBEDDING_BALANCE']='0' if v=='greedy' else '1'
            tests=[('query',c,r) for c in (1,8,32)]+[('mixed',8,r),('doc',8,r)]
            test('new' if v=='greedy' else v,[m],tests,'-greedy' if v=='greedy' else '-repeatAB')
for i in [5,6,8,9]:
    m=models[i]
    for r in range(3):
        for mode in ['query','doc']:
            names={v:api(m,mode,v,r,tag='-repeatAB') for v in order(r)}
            print(check(names['new'],names['old']))
