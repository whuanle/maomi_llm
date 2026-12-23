"""Keep official test photos separate from recognition diagnostics on labeled train photos."""
import hashlib, json, math, shutil
from pathlib import Path
from zipfile import ZipFile
from PIL import Image
from fetch_rctw import ROOT as root

def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def write(name,items):
    with (root/(name+'.jsonl')).open('w',encoding='utf8') as fp:
        for item in items: print(json.dumps(item,ensure_ascii=False),file=fp)
    print(name,len(items),sum(x['split']=='test' for x in items))

def warm(name):
    data=Path('artifacts/ocr-cpu/data')
    out=[]
    for s in (data/(name+'.jsonl')).read_bytes().splitlines():
        x=json.loads(s)
        if x['split']!='warm':continue
        src=data/x['path']
        dst=root/'warm'/src.name
        dst.parent.mkdir(exist_ok=True)
        shutil.copyfile(src,dst)
        assert digest(dst)==x['sha256']
        x['path']=dst.relative_to(root).as_posix()
        out.append(x)
    return out

def samples():
    index=json.loads((root/'index.json').read_bytes())
    gt=ZipFile(root/'gt.zip')
    pp,diag,lines=warm('pages'),warm('pages'),warm('lines')
    for split in ['test','train']:
        labels=json.loads(gt.read(f'dsdl_OCR_full/set-{split}/{split}_samples.json'))['samples']
        byname={Path(x['image']['img_path']).name:x for x in labels}
        for item in index:
            if item['split']!=split:continue
            filename=item['file']
            src=root/split/filename
            assert digest(src)==item['sha256']
            page='rctw-'+split+'-'+src.stem
            label=byname[filename]
            im=Image.open(src).convert('RGB')
            w,h=im.size
            assert [h,w]==label['image']['image_shape'],(filename,w,h,label['image'])
            scale=min(1,2400/max(w,h),math.sqrt(4000000/(w*h)))
            path=src
            if scale<1:
                im=im.resize((int(w*scale),int(h*scale)),Image.Resampling.LANCZOS)
                path=root/'pages'/(page+'.jpg')
                path.parent.mkdir(exist_ok=True)
                im.save(path,quality=95)
            boxes=[]
            for i,obj in enumerate(label['instances']):
                poly=[[x*im.width/w,y*im.height/h] for x,y in obj['polygon'][0]]
                xs,ys=zip(*poly)
                box=[max(0,math.floor(min(xs))),max(0,math.floor(min(ys))),
                     min(im.width,math.ceil(max(xs))),min(im.height,math.ceil(max(ys)))]
                text=obj['text']
                ignore=obj['difficult'] or not text.strip() or text.strip() in ('###','*') or box[2]<=box[0] or box[3]<=box[1]
                uid=page+f'-{i:03}'
                boxes.append(dict(id=uid,box=box,polygon=poly,text=text,ignore=ignore))
                if ignore:continue
                crop=im.crop(box)
                dst=root/'lines'/(uid+'.png')
                dst.parent.mkdir(exist_ok=True)
                crop.save(dst)
                lines.append(dict(id=uid,source='RCTW-17',upstream=split,path=dst.relative_to(root).as_posix(),
                                  sha256=digest(dst),page=page,box=box,split='test',width=crop.width,height=crop.height,text=text))
            (pp if split=='test' else diag).append(dict(id=page,path=path.relative_to(root).as_posix(),
                sha256=digest(path),source_sha256=item['sha256'],source='RCTW-17',split='test',
                upstream=split,width=im.width,height=im.height,boxes=boxes))
    write('pages',pp)
    write('labeled',diag)
    write('lines',lines)

if __name__=='__main__':samples()
