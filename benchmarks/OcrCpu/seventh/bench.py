"""Run from the OCR worktree root after sixth/bench.py. Run one timing job at a time."""
from pathlib import Path
import json,sys,subprocess,os,hashlib
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from run import A,B,M,R,execute,order,run as run_crop
ROOT=Path('G:/ocr-seven')
DATA=Path('G:/ocr-six')
SETS=('rctw','total')
CORES=[2,4,6,8]
DOT=dict(DOTNET_PROCESSOR_COUNT='4',DOTNET_ReadyToRun='0',DOTNET_TieredCompilation='0',OCR_MIN_WORKERS='1',OCR_REUSE_RGB='0')

def read(p):return [json.loads(line) for line in p.read_bytes().splitlines()]
def run(d,key,stage,r,w=4):
    base=DATA/d
    dst=ROOT/stage/d/f'{key}-{r}'
    task='page' if stage=='pages' else 'det-net'
    dump=stage in ('proof','full')
    src='pages.jsonl' if task=='page' else 'det/proof.jsonl' if stage=='proof' else 'det/manifest.jsonl'
    manifest=order(base/src,r)
    env=dict(DOT,OCR_DUMP=str(int(dump)),DOTNET_PROCESSOR_COUNT=str(w),OCR_REUSE_RGB=str(int(task=='page')))
    if key=='ov2':
        execute(dst,[R/'venv/Scripts/python.exe',B/'reference/run.py','--engine','ov','--ov-static',
            '--manifest',manifest,'--model',M/'det.onnx','--out',dst,'--cpus','2,4,6,8',
            '--round',r,'--workers',2,'--threads',2,'--reuse'],{},CORES)
    else:
        execute(dst,['dotnet',A/key/'Runner.dll',task,manifest,'test',dst,M/'v4.gguf',M/'det.onnx',w,True,'v4'],
            env,CORES[:w])
    rows=read(dst/'rows.jsonl')
    assert [x['id'] for x in rows]==[x['id'] for x in read(manifest) if x['split']=='test']
    assert all(not x.get('error') for x in rows)
    if task=='page':
        old=read(base/'runs'/f'page-maomi-{r}'/'rows.jsonl')
        assert [(x['id'],x['boxes']) for x in old]==[(x['id'],x['boxes']) for x in rows]
    if dump:
        ref=base/'proof/det-maomi-0' if stage=='proof' else dst.parent/'f7base-0'
        assert [x['id'] for x in rows]==[x['id'] for x in read(ref/'rows.jsonl')]
        hashes=[]
        for i in range(len(rows)):
            f=f'output/{i:06}.bin'
            data=(dst/f).read_bytes()
            assert len(data)==409600*4 and data==(ref/f).read_bytes(),(d,key,i)
            hashes.append(hashlib.sha256(data).hexdigest())
        (dst/'sha256.txt').write_text('\n'.join(hashes))

def rotation():
    for r in range(3):
        for d in SETS:
            for mode in (['normal','rotate'] if r!=1 else ['rotate','normal']):
                out=ROOT/'quality'/f'{d}-{mode}-{r}'
                if (out/'summary.json').exists():continue
                subprocess.run(['dotnet',ROOT/'rotation-bin/Rotation.dll',mode,order(DATA/d/'lines.jsonl',r),
                    M/'v4.gguf',out],env={**os.environ,**DOT,'DOTNET_PROCESSOR_COUNT':'1'},check=True)
    subprocess.run([sys.executable,B/'seventh/quality/compare.py','--rounds','3'],check=True)

if __name__=='__main__':
    for stage in sys.argv[1:]:
        if stage=='recognition':
            keys=['f5addr','f7panel','f7ctc','f7both']
            for r in range(3):
                for key in keys[r:]+keys[:r]:
                    run_crop('sevenrec2','crop',key,4,r=r,split='test',minimum=True,data=DATA/'rctw/lines.jsonl')
            continue
        if stage=='rotation':
            rotation()
            continue
        keys={'proof':['f7base','f7ring','f7mean','f7vec'],'tune':['f7base','f7ring','f7mean','f7vec'],
              'full':['f7base','f7final'],'single':['f7base','f7final'],'pages':['f7base','f7final'],
              'det':['f7base','f7final','ov2']}[stage]
        for r in range(1 if stage in ('proof','full') else 3):
            for d in (['rctw'] if stage=='tune' else SETS):
                k=r%len(keys)
                for key in keys[k:]+keys[:k]:
                    run(d,key,stage,r,1 if stage=='single' else 4)
