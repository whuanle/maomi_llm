from measure import *
import csv
for r,order in enumerate((('old','rope','panel'),('panel','old','rope'),('rope','panel','old'))):
    for i in (8,9):
        for mode,n in [('query',100),('doc',12)]:
            names={v:bench.api(models[i],mode,v,r,n=n,tag='-pilot') for v in order}
            for v in ['rope','panel']:
                print(bench.check(names[v],names['old']),flush=True)
