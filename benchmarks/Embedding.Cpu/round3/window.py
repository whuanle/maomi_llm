from measure import *
for r in range(3):
    for mode in ('doc','length'):
        names=[bench.api(models[8],mode,v,r,tag='-window') for v in (('panel','window') if r!=1 else ('window','panel'))]
        print(bench.check(*names))
