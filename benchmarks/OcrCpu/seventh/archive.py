"""Package aggregate evidence, sources and per-sample timings without pictures, labels or model output."""
from bench import ROOT,A,B,read
from pathlib import Path
import zipfile,json,hashlib
from results import OUT

def main():
    dest=A/'seventh'
    dest.mkdir(exist_ok=True)
    hashes={}
    with zipfile.ZipFile(dest/'ocr-seven.zip','w',zipfile.ZIP_DEFLATED) as z:
        def add(name,data):
            assert name not in hashes
            hashes[name]=hashlib.sha256(data).hexdigest()
            z.writestr(name,data)
        for folder in [OUT.parent,Path('src/Maomi.LLM.Runtime.Ocr.PpOcrV6.Tiny.Det.Fp32'),
                       Path('tests/Maomi.LLM.Ocr.PpOcrV6.Tiny.Det.Fp32.Consumer')]:
            for p in sorted(folder.rglob('*')):
                if p.is_file() and not {'bin','obj','__pycache__'}.intersection(p.parts):
                    add(p.as_posix(),p.read_bytes())
        helper=Path('src/Maomi.LLM.Runtime.Ocr.Helper/OcrImageOrientationExtensions.cs')
        add(helper.as_posix(),helper.read_bytes())
        validation=A/'validation/seven'
        summary=json.loads((validation/'summary.json').read_bytes())
        summary['tests']=sorted(summary['tests'])
        add('validation/summary.json',json.dumps(summary,indent=2).encode())
        for name in ['build.json','packages.json','aot-test-v6.log',
                     'isolated-noavx2-v6.log','isolated-scalar-v6.log']:
            add('validation/'+name,(validation/name).read_bytes())
        for p in [*ROOT.glob('full/*/*/sha256.txt'),*ROOT.glob('service/*/memory.json'),
                  ROOT/'quality/policy.json',ROOT/'quality/development.csv']:
            add('raw/'+p.relative_to(ROOT).as_posix(),p.read_bytes())
        allowed={'ms','detMs','readMs','cropMs','decodeMs','recMs','queueMs','recognitionMs','detectMs',
                 'calls','ctcMs','reviewMs','status','start_ms','end_ms','worker','index','round'}
        paths=[*ROOT.rglob('rows.jsonl'),*ROOT.glob('service/*/requests.jsonl'),*(A/'sevenrec2').glob('*/rows.jsonl')]
        for p in sorted(paths):
            if p.parent==ROOT/'quality/crop':continue
            rows=[]
            for item in read(p):
                row={k:v for k,v in item.items() if k in allowed and isinstance(v,(int,float))}
                row['id_sha256']=hashlib.sha256(item['id'].encode()).hexdigest()
                rows.append(json.dumps(row,separators=(',',':')))
            rel=p.relative_to(ROOT) if p.is_relative_to(ROOT) else p.relative_to(A)
            add('raw/'+rel.as_posix(), ('\n'.join(rows)+'\n').encode())
        z.writestr('sha256.json',json.dumps(hashes,indent=2))
    with zipfile.ZipFile(dest/'ocr-seven.zip') as z:
        for k,v in hashes.items():assert hashlib.sha256(z.read(k)).hexdigest()==v
    print(len(hashes),'files verified')

if __name__=='__main__':main()
