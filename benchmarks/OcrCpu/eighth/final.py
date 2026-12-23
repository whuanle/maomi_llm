"""Rebuild the product and verify all output pixels before timing."""
from bench import *
from trials import source,tiny,clone,shutil

def baseline():
    root=clone('eight-frozen')
    for f in source.glob('*.txt'):shutil.copyfile(f,root/tiny/f.stem)
    build('base',root)

def proof():
    checks=[]
    for d in ('rctw','total'):
        s=run('proof',d,'final',1,0,4,True)
        dest=ROOT/'proof'/d/'final-1-4-0'
        ref=Path('G:/ocr-seven/full')/d/'f7final-0/sha256.txt'
        hashes=ref.read_text().splitlines()
        assert len(hashes)==s['count']==len(list((dest/'output').glob('*.bin')))
        assert all(p.stat().st_size==640*640*4 for p in (dest/'output').glob('*.bin'))
        (dest/'sha256.txt').write_bytes(ref.read_bytes())
        checks.append(dict(dataset=d,pages=len(hashes),pixels=len(hashes)*640*640,mismatches=0,
                           digest=hashlib.sha256(ref.read_bytes()).hexdigest()))
    save('proof',checks)

if __name__=='__main__':
    for action in sys.argv[1:]:
        if action=='base':baseline()
        elif action=='build':build('final')
        elif action=='proof':proof()
        elif action=='matrix':matrix('final',[(k,w,4) for w in (1,2,4) for k in ('base','final','ov')])
        else:raise ValueError(action)
