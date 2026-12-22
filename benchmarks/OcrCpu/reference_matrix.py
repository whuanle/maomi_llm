"""Run the selected reference configurations, with separate raw output checks."""
from run import run
for r in range(3):
    for mode in ['rec-net','det-net']:
        rec = mode=='rec-net'
        configs=[('ort',4 if rec else 2,1),('ov',4 if rec else 1,1),('paddle',1 if rec else 4,8 if rec else 1)]
        for engine,w,b in (configs if r%2==0 else configs[::-1]):
            run('ref',mode,engine,w,4//w,r,'test',batch=b)
for mode in ['rec-net','det-net']:
    for e in ['ort','ov','paddle']:
        run('numerics',mode,e,split='tune',dump=True)

