"""Serialize local benchmarks. Run from the isolated repository root."""
import argparse, hashlib, json, os, pathlib, psutil, random, subprocess, sys
P=pathlib.Path
A=P('artifacts/ocr-cpu')
B=P('benchmarks/OcrCpu')
R=A/'reference'
D=P('../maomi_llm/artifacts/model-research/ocr')
M=A/'models'
def order(src,r):
    dst=src.with_name(f'{src.stem}-r{r}.jsonl')
    rows=[json.loads(line) for line in src.read_text(encoding='utf-8-sig').splitlines()]
    with dst.open('w',encoding='utf8') as f:
        for split in dict.fromkeys(x['split'] for x in rows):
            part=[x for x in rows if x['split']==split]
            random.Random(20261222+r).shuffle(part)
            for row in part: print(json.dumps(row,ensure_ascii=False),file=f)
    return dst

def execute(dst,cmd,env,cpus):
    if (dst/'summary.json').exists():
        saved=json.loads((dst/'command.json').read_text())
        if saved!=dict(args=list(map(str,cmd)),env=env,cpus=list(cpus)): raise ValueError(f'Configuration conflict: {dst}')
        return
    dst.mkdir(parents=True,exist_ok=True)
    print(dst,flush=True)
    proc=psutil.Process()
    old=proc.cpu_affinity()
    args=list(map(str,cmd))
    (dst/'command.json').write_text(json.dumps(dict(args=args,env=env,cpus=cpus),indent=1))
    try:
        proc.cpu_affinity(cpus)
        with (dst/'run.log').open('w',encoding='utf8') as log:
            p=subprocess.run(args,env={**os.environ,**env},stdout=log,stderr=subprocess.STDOUT)
            if not (dst.parent.name=='edges' and p.returncode==2): p.check_returncode()
    finally:
        proc.cpu_affinity(old)
    s=json.loads((dst/'summary.json').read_text())
    print(round(s.get('rate',s.get('throughput')),3),flush=True)

def run(name,mode,engine,workers=1,threads=1,r=0,split='tune',cpus=(2,4,6,8),fp=True,r2r=0,
        dump=False,batch=1,version='v4',data=None,rec='v4.gguf',det='det.onnx',minimum=False):
    if workers*threads>len(cpus): raise ValueError('Over budget')
    folder=A/name/f'{mode}-{engine}-w{workers}t{threads}b{batch}-r{r}'
    net=mode in ('rec-net','det-net')
    if data is None:
        if net: data=A/mode[:3]/'manifest.jsonl'
        else: data=A/'data'/('lines.jsonl' if mode in ('line','crop','export-rec') else 'pages.jsonl')
    manifest=order(data,r)
    if engine in ('ort','ov','paddle','paddle-plain'):
        assert net
        isrec=mode=='rec-net'
        paddle=engine.startswith('paddle')
        env=R/(('paddle26' if isrec else 'paddle32') if paddle else 'venv')
        model=(D/'rec-static.onnx' if isrec else M/det)
        if paddle: model=R/('ch_PP-OCRv4_rec_infer' if isrec else 'v6det')
        args=[env/'Scripts/python.exe',B/'reference/run.py','--engine',engine,'--out',folder,
              '--manifest',manifest,'--model',model,'--workers',workers,'--threads',threads,
              '--cpus',','.join(map(str,cpus)),'--round',r,'--split',split,'--batch',batch,
              '--dump' if dump else '--reuse']
        if isrec: args+=['--dictionary',D/'ctc-characters.json']
        if engine=='ov': args+=['--ov-static']
        execute(folder,args,{},list(cpus))
    else:
        env=dict(DOTNET_TieredCompilation='0',DOTNET_PROCESSOR_COUNT=str(threads if mode in
             ('page','pixels','export-det') else len(cpus)),DOTNET_ReadyToRun=str(r2r),OCR_DUMP=str(int(dump)))
        if minimum: env['OCR_MIN_WORKERS']='1'
        if net and engine.endswith('-net') and mode=='det-net' and threads!=1:
            raise ValueError('det-net uses shared sessions, set workers to one per CPU')
        execute(folder,['dotnet',A/engine/'Runner.dll',mode,manifest,split,folder,M/rec,M/det,workers,fp,version],env,list(cpus))

if __name__=='__main__':
    if sys.argv[1]=='tune-ref':
        for mode in ('rec-net','det-net'):
            for w in (4,2,1):
                for e in ('ort','ov','paddle'):
                    run('tune-ref',mode,e,w,4//w)
            for b in (4,8):
                run('tune-ref',mode,'paddle',1,4,batch=b)
    if sys.argv[1]=='ab':
        for r in range(3):
            for e in (sys.argv[2:] if r!=1 else sys.argv[2:][::-1]):
                for w in (1,4): run('tune', 'crop',e,w,r=r,cpus=(2,) if w==1 else (2,4,6,8))
