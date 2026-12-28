"""Eight independent closed-loop query permits, separate document permits."""
from measure import *
for r,order in enumerate((((4,8),(2,8),(2,2)),((2,2),(4,8),(2,8)),((2,8),(2,2),(4,8)))):
    for m in models[:4]:
        for n,d in order:
            os.environ['MAOMI_EMBEDDING_LONG_WORKERS']=str(n)
            http2.test('sched',[m],[('mixed',8,r)],f'-l{n}d{d}',doc_clients=d)
