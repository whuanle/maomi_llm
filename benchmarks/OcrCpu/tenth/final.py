"""Build the selected product, check full maps, then time without dumps."""
from trials import *
def proof():
    rows=[]
    for w in (2,1,4):
        for d in ('rctw','total'):
            s=run('proof',d,'final',w,0,4,True)
            dest=ROOT/'proof'/d/f'final-{w}-4-0'
            ref=Path('G:/ocr-nine/proof')/d/'final-1-4-0/sha256.txt'
            files=sorted((dest/'output').glob('*.bin'))
            hashes=[hashlib.sha256(p.read_bytes()).hexdigest() for p in files]
            assert all(p.stat().st_size==640*640*4 for p in files)
            assert len(hashes)==s['count'] and hashes==ref.read_text().splitlines()
            (dest/'sha256.txt').write_text('\n'.join(hashes)+'\n')
            rows.append(dict(dataset=d,sessions=w,pages=len(hashes),pixels=len(hashes)*640*640,
                mismatches=0,high=s['high'],digest=hashlib.sha256(ref.read_bytes()).hexdigest()))
            save('proof',rows)
def measure():
    rows=[]
    # Rotate all three engines through first, middle and last positions.
    for r in range(5):
        for d in ('rctw','total'):
            for w in (2,1,4):
                engines=['base','final','ov']
                i=r%3
                for key in engines[i:]+engines[:i]:
                    rows.append(run('matrix',d,key,w,r))
                    save('matrix',rows)
if __name__=='__main__':
    for action in sys.argv[1:]:
        if action=='base':prepare('base')
        elif action=='build':build('final')
        elif action=='proof':proof()
        elif action=='matrix':measure()
        elif action=='one':
            rows=[]
            for r in range(3):
                engines=['base','final','ov']
                for d in ('rctw','total'):
                    for key in engines[r:]+engines[:r]:
                        rows.append(run('one',d,key,1,r,1))
                        save('one',rows)
        else:raise ValueError(action)
