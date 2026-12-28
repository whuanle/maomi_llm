"""Offline. Run in benchmarks/Embedding.Cpu after extracting round2/requests.zip."""
from pathlib import Path
import sys,os,json,csv,re,hashlib,zipfile
here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parent))
import stats,quality
stats.out=here/'raw'
quality.out=here

def summarize():
    rows=stats.summarize()
    for x in rows:
        if x['mode']=='query' and x['layout'] in ('w4c8','w4t1b1','w4b8t4p1c8-new','w4b8t4p1c8-old','w4b1t1p0c8-ort'):
            print(x['layer'],x['engine'],x['model'],x['layout'],x['rounds'],round(x['qps'],1),round(x['p95'],1),int(x['rejected']))
    return rows
def archive():
    name=here/'requests.zip'
    with zipfile.ZipFile(name,'w',zipfile.ZIP_DEFLATED,compresslevel=9) as z:
        for f in sorted(stats.out.iterdir()):
            if f.suffix in ('.csv','.time','.json'):z.write(f,f.name)
    (here/'requests.sha256').write_text(hashlib.sha256(name.read_bytes()).hexdigest()+'  requests.zip\n')
def unpack():
    name=here/'requests.zip'
    assert hashlib.sha256(name.read_bytes()).hexdigest()==(here/'requests.sha256').read_text().split()[0]
    stats.out.mkdir(exist_ok=True)
    with zipfile.ZipFile(name) as z:
        for n in z.namelist():
            if Path(n).name!=n:raise ValueError(n)
            p=stats.out/n
            if p.exists():
                if p.read_bytes()!=z.read(n):raise FileExistsError(p)
            else:p.write_bytes(z.read(n))
if __name__=='__main__':
    if 'unpack' in sys.argv:unpack()
    summarize()
    if 'archive' in sys.argv:archive()
