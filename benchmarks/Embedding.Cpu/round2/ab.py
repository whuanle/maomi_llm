from bench import *
psutil.Process().cpu_affinity([13,14,15])
for i in [7,9]:
    for mode,n in [('query',100),('doc',16)]:
        for r in range(3):
            names={v:api(models[i],mode,v,r,n=n,tag='-down') for v in (['lean','full'] if r!=1 else ['full','lean'])}
            result=check(names['full'],names['lean'])
            def elapsed(v):return float(next(csv.DictReader((raw/(names[v]+'.time')).open()))['ms'])
            print('AB',i,mode,r,round(elapsed('lean')/elapsed('full'),3),result['maxAbs'],flush=True)
