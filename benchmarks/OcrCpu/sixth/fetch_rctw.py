"""Stream the prefix of OpenDataLab's RCTW-17 release. Do not extract arbitrary paths."""
import hashlib, json, re, tarfile, time, requests
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from zipfile import ZipFile

ROOT = Path('G:/ocr-six/rctw')
URL = 'https://www.modelscope.cn/datasets/OpenDataLab/RCTW-17/resolve/master/'
SIZE = 16414904050
STEP = 32 << 20


def fetch(pos):
    end = min(pos + STEP, SIZE)
    dst = ROOT / f'{pos}.part'
    if dst.exists() and dst.stat().st_size == end-pos:
        return dst
    for i in range(5):
        try:
            resp = requests.get(URL+'raw/RCTW-17.tar.gz', headers={'Range':f'bytes={pos}-{end-1}'}, timeout=60)
            resp.raise_for_status()
            assert resp.headers['Content-Range'] == f'bytes {pos}-{end-1}/{SIZE}' and len(resp.content)==end-pos
            dst.write_bytes(resp.content)
            return dst
        except Exception:
            if i==4: raise
            time.sleep(2**i)


class Stream:
    def __init__(self,pool):
        self.pool=pool
        self.pending=[]
        self.pos=0
        first=ROOT/'first.gz'
        if first.exists() and first.stat().st_size==536870912:
            self.pos=first.stat().st_size
            self.pending.append(pool.submit(lambda:first))
        self.fd=None

    def read(self,n):
        while True:
            if self.fd:
                b=self.fd.read(n)
                if b: return b
                self.fd.close()
            while len(self.pending)<5 and self.pos<SIZE:
                self.pending.append(self.pool.submit(fetch,self.pos))
                self.pos+=STEP
            if not self.pending: return b''
            self.fd=self.pending.pop(0).result().open('rb')


if __name__=='__main__':
    ROOT.mkdir(parents=True,exist_ok=True)
    if not (ROOT/'gt.zip').exists():
        res=requests.get(URL+'dsdl/dsdl_OCR_full.zip',timeout=30)
        res.raise_for_status()
        (ROOT/'gt.zip').write_bytes(res.content)
    gt_sha='7d98dc7a577ecf79a2aad34f43a802338fd0b35b36984265d2b084248796f11e'
    if hashlib.sha256((ROOT/'gt.zip').read_bytes()).hexdigest()!=gt_sha:
        raise ValueError('Unexpected RCTW-17 annotations')
    expected='cc05545c85758912546c9ea5fe28c6295a3ff0be22fa7903ce3876d214146471'
    index_path=ROOT/'index.json'
    if index_path.exists():
        if hashlib.sha256(index_path.read_bytes()).hexdigest()!=expected:
            raise ValueError('RCTW-17 source index mismatch')
        for item in json.loads(index_path.read_bytes()):
            path=ROOT/item['split']/item['file']
            if hashlib.sha256(path.read_bytes()).hexdigest()!=item['sha256']:
                raise ValueError(f'Source image changed: {path}')
        print('All 340 source images verified')
        raise SystemExit(0)
    labels={}
    for split in ('train','test'):
        gt=ZipFile(ROOT/'gt.zip').read(f'dsdl_OCR_full/set-{split}/{split}_samples.json')
        labels[split]={Path(v['image']['img_path']).name:v for v in json.loads(gt)['samples']}
        print(split,len(labels[split]),sum(len(v['instances']) for v in labels[split].values()))
    counts={'test':0,'train':0}
    seen=set()
    index=[]
    with ThreadPoolExecutor(4) as pool, tarfile.open(fileobj=Stream(pool),mode='r|gz',bufsize=1<<20) as tar:
        for i,f in enumerate(tar):
            if i%500==0 or f.size>20000000:print(i,f.name,f.size,counts,flush=True)
            m=re.fullmatch(r'\./(?:icdar2017rctw_)?(train|test)(?:_images)?/(image_\d+\.jpg)',f.name)
            if not m: continue
            split,filename=m.groups()
            if counts[split]>=dict(train=220,test=120)[split]:continue
            if filename not in labels[split]: continue
            raw=tar.extractfile(f).read()
            sha=hashlib.sha256(raw).hexdigest()
            if sha in seen:continue
            seen.add(sha)
            dst=ROOT/split/filename
            dst.parent.mkdir(exist_ok=True)
            dst.write_bytes(raw)
            counts[split]+=1
            index.append(dict(name=f.name,sha256=sha,split=split,file=filename))
            if sum(counts.values())==340:break
    print(counts)
    manifest=json.dumps(index,indent=2).replace('\n','\r\n').encode()
    if hashlib.sha256(manifest).hexdigest()!=expected:
        raise ValueError('Archive order or image hashes changed')
    index_path.write_bytes(manifest)
