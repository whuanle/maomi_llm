"""Write a shareable benchmark archive. Deliberately exclude images, labels, responses and third-party binaries."""
from pathlib import Path
import hashlib, json,zipfile
from bench import ROOT,A,sets,read
from report import OUT
here=Path(__file__).resolve().parent
dest=A/'ocr-sixth-benchmark.zip'
if dest.exists():raise FileExistsError(dest)
files={}
def put(path,body):
    assert path not in files
    files[path]=body
for p in here.rglob('*'):
    if p.is_file() and not {'bin','obj','__pycache__'}.intersection(p.parts) and p.suffix in {'.cs','.csproj','.md','.cpp','.py','.csv','.svg'}:
        put('benchmarks/OcrCpu/sixth/'+p.relative_to(here).as_posix(),p.read_bytes())
for file in ['run.py','build.py','reference/build_host.py','reference/run.py','reference/OpenVino.cs','reference/Engines.cs','data/score.py','Runner/Runner.csproj','Runner/LineFit.cs','Runner/Program.cs']:
    put('benchmarks/OcrCpu/'+file,(here.parent/file).read_bytes())
for d in sets:
    base=ROOT/d
    for group in ['runs','extra','tune','profiles','proof']:
        for p in sorted((base/group).glob('*/summary.json')):
            prefix='evidence/'+d+'/'+group+'/'+p.parent.name+'/'
            values=json.loads(p.read_bytes())
            values.pop('command',None)
            put(prefix+'summary.json',json.dumps(values,indent=1).encode())
            path=p.parent/'rows.jsonl'
            allowed={'id','index','ms','readMs','decodeMs','detMs','cropMs','recMs','effective','worker','cpu_ms','prompt_ms','generated_ms','generated_tokens','prompt_tokens','cached_tokens','truncated','error'}
            rows=[]
            for row in read(path):
                assert not row.get('error')
                obj={k:v for k,v in row.items() if k in allowed}
                if row.get('boxes') is not None:obj['box_count']=len(row['boxes'])
                rows.append(json.dumps(obj,separators=(',',':')))
            put(prefix+'metrics.jsonl',('\n'.join(rows)+'\n').encode())
put('evidence/total/source.json',(ROOT/'total/source.json').read_bytes())
put('evidence/rctw/index.json',(ROOT/'rctw/index.json').read_bytes())
put('evidence/llama-compatibility.txt',(A/'datasets6/v4-llama.log').read_bytes())
put('SHA256SUMS',''.join(f'{hashlib.sha256(v).hexdigest()}  {n}\n' for n,v in sorted(files.items())).encode())
with zipfile.ZipFile(dest,'x',compression=zipfile.ZIP_DEFLATED) as z:
    for n,v in files.items():z.writestr(n,v)
with zipfile.ZipFile(dest) as z:
    assert z.testzip() is None
    for n,v in files.items():assert z.read(n)==v
print(dest,len(files),dest.stat().st_size,hashlib.sha256(dest.read_bytes()).hexdigest())
