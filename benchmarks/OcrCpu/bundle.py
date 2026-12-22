"""Build local evidence, excluding source images, tensors, models and page transcriptions."""
import json,subprocess,difflib,hashlib,zipfile,os
from pathlib import Path
from run import A,B
from acceptance import write
import csv

def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest() if p.is_file() else None

def patch():
    inherited=json.loads((A/'inherited.json').read_text())
    files=subprocess.check_output(['git','status','--porcelain','--untracked-files=all'],text=True)
    changed=[]
    diff=[]
    for line in files.splitlines():
        s=line[3:]
        p=Path(s)
        if s.startswith('benchmarks/OcrCpu/') or s in inherited and digest(p)==inherited[s]: continue
        if not s.startswith(('src/Maomi.LLM.Runtime.Ocr.', 'src/Maomi.LLM.Web/', 'src/Maomi.LLM.Runtime.Onnx/',
                             'tests/Maomi.LLM.Ocr.','tests/Maomi.LLM.Runtime.Tests/','docs/model-cpu-optimization.md')):
            raise RuntimeError('Inspect unrelated file: '+s)
        if s.startswith('src/'):
            old=A/'http/frozen'/s
        else:
            old=Path('../maomi_llm')/s
        if s in inherited: assert digest(old)==inherited[s],s
        elif not line.startswith('??'):
            base=subprocess.check_output(['git','show','HEAD:'+s])
            assert old.read_bytes().replace(b'\r\n',b'\n')==base.replace(b'\r\n',b'\n'),s
        elif old.exists():raise RuntimeError('Conflict: '+s)
        before=old.read_text(encoding='utf8') if old.exists() else ''
        after=p.read_text(encoding='utf8')
        if before==after: continue
        changed.append(dict(path=s,base=digest(old),candidate=digest(p)))
        diff.append(f'diff --git a/{s} b/{s}\n')
        if not old.exists():diff.append('new file mode 100644\n')
        diff.extend(difflib.unified_diff(before.splitlines(True),after.splitlines(True),
                    'a/'+s if old.exists() else '/dev/null','b/'+s))
        if diff[-1][-1]!='\n':diff.append('\n\\ No newline at end of file\n')
    write(B/'changes.csv',changed)
    output=A/'source.patch'
    output.write_bytes(''.join(diff).encode())
    subprocess.run(['git','apply','--reverse','--check','--ignore-space-change',output],check=True)
    print('verified', len(changed),'changes')

def timings():
    keys=('id','ms','readMs','decodeMs','detMs','cropMs','recMs','effective')
    dst=A/'timings.csv'
    with dst.open('w',encoding='utf8',newline='') as stream:
        writer=csv.writer(stream)
        writer.writerow(['folder','run','seq',*keys,'boxes','effectiveWidthSum','wide','failed'])
        paths=set()
        for file,field in [('rounds.csv','run'),('trials.csv','name')]:
            with (B/file).open() as table:
                for r in csv.DictReader(table):
                    paths.add(A/r.get('folder',r.get('group'))/r[field]/'rows.jsonl')
        for path in sorted(paths):
            with path.open(encoding='utf-8-sig') as rows:
                for i,line in enumerate(rows):
                    x=json.loads(line)
                    boxes=x['boxes'] or []
                    writer.writerow([path.parent.parent.relative_to(A).as_posix(),path.parent.name,i,
                        *(x.get(k,'') for k in keys),len(boxes),sum(min(b['rawWidth'],320) for b in boxes),
                        sum(b['rawWidth']>320 for b in boxes),int(bool(x['error']))])
    return dst

def archive():
    file=A/'ocr-cpu-evidence.zip'
    entries=set()
    with zipfile.ZipFile(file,'w',zipfile.ZIP_DEFLATED,compresslevel=5) as z:
        def add(p):
            if p in entries:return
            entries.add(p)
            z.write(p)
        add(timings())
        add(A/'figures.png')
        for name in ('docs-test.log','audit_runs.log','inherited.json','validation2.log','replay.log'):
            f=A/name
            if f.exists():add(f)
        for stage in ('http/frozen','release-net-src'):
            for row in csv.DictReader((B/'changes.csv').open()):
                path=A/stage/row['path']
                if path.is_file():add(path)
        for record in sorted((A/'numerics/rec-net-ship-net-w1t1b1-r0/output').glob('*.bin')):
            old=A/'numerics/rec-net-base-net-w1t1b1-r0/output'/record.name
            if digest(old)!=digest(record):raise ValueError('probability mismatch')
        probabilities=sorted((A/'numerics/rec-net-ship-net-w1t1b1-r0/output').glob('*.bin'))
        assert len(probabilities)==95 and all(p.stat().st_size==1060000 for p in probabilities)
        z.writestr('probabilities.csv','index,base_and_ship_sha256\n'+''.join(f'{p.stem},{digest(p)}\n' for p in probabilities))
        for path in (A/'repeat-reproducibility').glob('*.csv'):add(path)
        for path in (A/'repeat-reproducibility').glob('*.json'):add(path)
        for path in (A/'repeat-reproducibility').glob('*/summary.json'):add(path)
        for path in (A/'repeat-reproducibility').glob('*/command.json'):add(path)
        for path in B.rglob('*'):
            if path.is_file() and not {'obj','bin','__pycache__'}.intersection(path.parts):add(path)
        for name in ['topology.json','dotnet.txt','tile.asm','register.asm','probe.csv','source.patch','validation/check1/consumers.csv',
                     'validation/check1/summary.json','validation/check1/commands.jsonl','validation/check1/packages.json']:
            add(A/name)
        for name in ('consumers.csv','summary.json','commands.jsonl','packages.json','build.json'):
            add(A/'validation/check2'/name)
        for folder in ['results','one','all','tune','tile','sweep','mobile','edges','aligned-test','aligned-tune',
                'hybrid','scheduler','multi','final','confirm','strict-final','strict','ship-test','ship-one','experiments','detection',
                'detector','detector-jit','ref','tune-ref','diag-final','diag-crop','diag-pixels','diag-r2r-*','numerics']:
            for parent in A.glob(folder):
                for pattern in ['summary.json','command.json','accuracy.json','accuracy.jsonl','*.tsv']:
                    for p in parent.rglob(pattern):add(p)
        for d in (A/'http').iterdir():
            if d.name.startswith(('web-new-c','web-old-c','web-detect','final-','ship-','soak')) or d.name in (
                'primary','mixture','scheduler','recover','sustained','serial-page','threads2','threads4'):
                for name in ('config.json','summary.json','memory.json','accuracy.json','rounds.csv'):
                    for p in d.rglob(name):add(p)
        add(A/'http/extras.csv')
        for p in (A/'http/recover').glob('recovery.json'):
            check=json.loads(p.read_text())
            z.writestr('recovery-check.json',json.dumps(dict(cancel=check['cancel'],status=check['recovered']['status'])))
    with zipfile.ZipFile(file) as z:assert z.testzip() is None
    print(file,len(entries),file.stat().st_size,digest(file))
if __name__=='__main__':patch();archive()

