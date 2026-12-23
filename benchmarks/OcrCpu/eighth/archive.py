"""Archive sources, aggregate evidence and numeric per-request timing. No images or OCR outputs."""
from bench import A,B,ROOT,OUT,read,hashlib,json,Path
from trials import tiny
import zipfile

def main():
    target=A/'eighth/ocr-eight.zip'
    target.parent.mkdir(exist_ok=True)
    hashes={}
    with zipfile.ZipFile(target,'w',zipfile.ZIP_DEFLATED) as z:
        def add(path,data=None):
            name=path.as_posix()
            assert name not in hashes
            if data is None:data=path.read_bytes()
            hashes[name]=hashlib.sha256(data).hexdigest()
            z.writestr(name,data)
        for folder in [OUT.parent,tiny,Path('tests/Maomi.LLM.Ocr.Web.Tests'),B/'http',B/'Runner']:
            for p in sorted(folder.rglob('*')):
                if p.suffix=='.csv' and folder!=OUT.parent:continue
                if p.is_file() and not {'bin','obj','__pycache__'}.intersection(p.parts) and p.suffix in (
                        '.cs','.csproj','.py','.csv','.md','.svg','.txt'):
                    add(p)
        for p in ['src/Maomi.LLM.Web/OcrUpload.cs','src/Maomi.LLM.Web/TinyDetectors.cs',
                  'src/Maomi.LLM.Web/Inference.cs','src/Maomi.LLM.Runtime.Ocr.Helper/OcrImage.cs',
                  'benchmarks/OcrCpu/check_docs.py','benchmarks/OcrCpu/http_compare.py']:
            add(Path(p))
        validation=A/'validation/eight'
        summary=json.loads((validation/'summary.json').read_bytes())
        summary['tests']=sorted(summary['tests'])
        add(Path('validation/summary.json'),json.dumps(summary,indent=2).encode())
        for name in ['build.json','packages.json','aot-test-v6.log','test-Ocr.Web.Tests-0.log',
                     'isolated-noavx2-v6.log','isolated-scalar-v6.log']:
            add(Path('validation')/name,(validation/name).read_bytes())
        allowed={'ms','queueMs','cpuMs','readMs','cropMs','decodeMs','recMs','recognitionMs','detectMs',
                 'calls','status','start_ms','end_ms','worker','index','round','uploadBytes','boxes'}
        log=(ROOT/'extended/total/raw-0/server.log').read_bytes()
        assert b'Released: sessions=0, reserved=0, pixels=0, permits=0' in log
        add(Path('raw/extended/released.txt'),log.strip().splitlines()[-1])
        for stage in ['scan','tune','compare','bridge','proof','final','webtest','document','long',
                      'combined-web','combined-doc','extended']:
            for folder in sorted((ROOT/stage).glob('*/*/summary.json')):
                folder=folder.parent
                rel=Path('raw')/folder.relative_to(ROOT)
                for name in ['sha256.txt','memory.json']:
                    if (folder/name).exists():add(rel/name,(folder/name).read_bytes())
                p=folder/'requests.jsonl'
                if p.exists():
                    config=json.loads((folder/'config.json').read_bytes())
                    keep={k:config[k] for k in ('cpus','assemblies','manifest','seed','tieredCompilation','readyToRun')}
                    add(rel/'config.json',json.dumps(keep,indent=2).encode())
                else:p=folder/'rows.jsonl'
                rows=[]
                for item in read(p):
                    row={k:v for k,v in item.items() if k in allowed and isinstance(v,(int,float))}
                    row['id_sha256']=hashlib.sha256(item['id'].encode()).hexdigest()
                    rows.append(json.dumps(row,separators=(',',':')))
                add(rel/p.name,('\n'.join(rows)+'\n').encode())
        z.writestr('sha256.json',json.dumps(hashes,indent=2))
    with zipfile.ZipFile(target) as z:
        for k,v in hashes.items():assert hashlib.sha256(z.read(k)).hexdigest()==v
    print(target,len(hashes),'files verified')

if __name__=='__main__':main()
