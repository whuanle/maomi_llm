from matrix2 import *
os.environ['EMBED_RESUME']='1'
for i in [0,1,2,3,4,5,7]:
    m=models[i]
    for r in range(3):
        for v in order(r):
            name=api(m,'length',v,r,1,1)
            print(check(name,api(m,'length','new')))
            if i in (0,1,2,4,5):
                for mode in ('query','doc'):
                    run.execute(m,mode,v,1,8,r,flags=['packed','batch'],tag='-batch')
                    print(check(f'{v}-{m}-{mode}-w1c8-r{r}-batch',api(m,mode,'new',r)))
