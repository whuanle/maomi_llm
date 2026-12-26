"""One-minute, fixed-rate HTTP checks, split into three 20-second windows."""
from follow import *
if __name__=='__main__':
    psutil.Process().cpu_affinity([8,9,10,11])
    for model,hz in zip(models[:2],[300,600]):
        test('fast',[model],[('query',64,r) for r in range(3)],4,8,4,rate=hz,tag='-steady')
