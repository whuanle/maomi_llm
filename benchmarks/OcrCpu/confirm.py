"""Longer paired repetitions for noisy 95-line candidates and the strict fallback."""
from run import run,A
from data.score import load
from pathlib import Path
for r in range(3):
    for e in ['release','se','expand','se-expand'][::1 if r!=1 else -1]:
        run('confirm','crop',e,4,r=r,split='test',minimum=True)
    for e in ['stock','release'][::1 if r!=1 else -1]:
        run('strict-final','crop',e,4,r=r,split='test',fp=False,minimum=True)
for folder,version in [('strict-final','stock'),('confirm','release')]:
    ref=load(A/folder/f'crop-{version}-w4t1b1-r0/rows.jsonl')
    for d in (A/folder).glob('*/rows.jsonl'):
        rows=load(d)
        assert len(rows)==len(ref)==1000
        for k,x in rows.items():
            assert all(x[a]==ref[k][a] for a in ['text','confidence','scores','ids']), (d,k)
    print(folder,'exact',len(ref))

