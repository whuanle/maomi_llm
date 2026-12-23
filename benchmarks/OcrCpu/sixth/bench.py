"""Run from the isolated repository root. Each child exits before the next starts."""
from pathlib import Path
import sys, json, hashlib, os
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from run import A,B,D,M,R,execute,order

ROOT=Path("G:/ocr-six")
J=ROOT/"jit"
CORES=[2,4,6,8]
ENGINES=['maomi','ov','torch']
DOT=dict(DOTNET_PROCESSOR_COUNT='4',DOTNET_ReadyToRun='0',DOTNET_TieredCompilation='0',OCR_MIN_WORKERS='1',OCR_REUSE_RGB='0')
TORCH=dict(ONEDNN_DEFAULT_FPMATH_MODE='STRICT',DNNL_DEFAULT_FPMATH_MODE='STRICT',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1')
sets=('rctw','total')
def read(p):return [json.loads(line) for line in p.read_bytes().splitlines()]

def subset(path,out,n,w=3):
    rows=read(path)
    warm=[x for x in rows if x['split']=='warm'][:w]
    test=[x for x in rows if x['split']=='test']
    test.sort(key=lambda x:hashlib.sha256(('six-20261222/'+x['id']).encode()).digest())
    assert len(test)>=n and warm
    with out.open('w',encoding='utf8') as f:
        for x in warm+test[:n]:
            x=dict(x,path=os.path.relpath(path.parent/x['path'],out.parent))
            print(json.dumps(x,ensure_ascii=False),file=f)

def prepare(d):
    base=ROOT/d
    for mode,src in [('det','pages'),('rec','lines')]:
        file=base/(src+'.jsonl')
        rows=read(file)
        assert len(set(x['id'] for x in rows))==len(rows)
        assert not set(x['sha256'] for x in rows if x['split']=='warm') & set(x['sha256'] for x in rows if x['split']=='test')
        subset(file,base/('small-'+src+'.jsonl'),12)
        if mode=='rec':subset(file,base/'http.jsonl',40,2)
        # Keep the export in original order; randomize each repetition only once.
        dst=base/mode
        execute(dst,['dotnet',A/'f5addr/Runner.dll','export-'+mode,file,'test',dst,M/'v4.gguf',M/'det.onnx',1,True,'v4'],DOT,CORES)
        assert [x['id'] for x in read(dst/'manifest.jsonl')]==[x['id'] for x in rows]
        subset(dst/'manifest.jsonl',dst/'proof.jsonl',32 if mode=='rec' else 16)

def host(d,mode,engine,r=0,small=False):
    base=ROOT/d
    src='lines' if mode=='crop' else ('labeled' if mode=='labeled' else 'pages')
    prefix='small-' if small else ''
    manifest=order(base/(prefix+src+'.jsonl'),r)
    dst=base/'runs'/f'{prefix}{mode}-{engine}-{r}'
    task='page' if mode=='labeled' else mode
    if engine=='maomi':
        args=[A/'f5addr/Runner.dll',task,manifest,'test',dst,M/'v4.gguf',M/'det.onnx',4,True,'v4']
    elif engine=='ov':
        args=[R/'host/Host.dll',task,manifest,'test',dst,D/'rec-static.onnx',M/'det.onnx',4,1,'ov']
    else:
        args=[ROOT/'bridge/bin/Host.dll',task,manifest,'test',dst,J/'rec.pt',J/'det.pt',4,1,'torch']
    execute(dst,['dotnet',*args],{**DOT,**(TORCH if engine=='torch' else {})},CORES)
    summary=json.loads((dst/'summary.json').read_bytes())
    assert summary['success']==summary['count']
    assert [x['id'] for x in read(dst/'rows.jsonl')]==[x['id'] for x in read(manifest) if x['split']=='test']

def net(d,mode,engine,r=0,proof=False,w=4,t=1,tune=False):
    base=ROOT/d
    manifest=base/mode/('proof.jsonl' if proof else 'manifest.jsonl')
    dst=base/('proof' if proof else 'tune' if tune else 'runs')/f'{mode}-{engine}-{r}'
    if tune:dst=dst.with_name(dst.name+f'-{w}x{t}')
    if tune:
        part=base/mode/'tune.jsonl'
        subset(manifest,part,160 if mode=='rec' else 40)
        manifest=part
    ordered=order(manifest,r)
    if engine=='maomi':
        execute(dst,['dotnet',A/'f5addr-net/Runner.dll',mode+'-net',ordered,'test',dst,M/'v4.gguf',M/'det.onnx',w,True,'v4'],
                dict(DOT,OCR_DUMP=str(int(proof))),CORES)
    else:
        args=([sys.executable,B/'sixth'/('torch_net.py' if mode=='rec' else 'torch_det.py')] if engine=='torch'
              else [R/'venv/Scripts/python.exe',B/'reference/run.py','--engine','ov','--ov-static'])
        args+=['--manifest',ordered,'--out',dst,'--cpus','2,4,6,8','--round',r,'--workers',w,'--threads',t,
               '--model',D/'rec-static.onnx' if mode=='rec' else M/'det.onnx','--dump' if proof else '--reuse']
        if mode=='rec': args+=['--dictionary',D/'ctc-characters.json']
        execute(dst,args,{},CORES)
    assert [x['id'] for x in read(dst/'rows.jsonl')]==[x['id'] for x in read(ordered) if x['split']=='test']

def http(d):
    for name in ('maomi','llama'):
        dst=ROOT/d/'runs'/('http-'+name+'-0')
        args=[sys.executable,B/'sixth/llama.py','--manifest',ROOT/d/'http.jsonl','--out',dst]
        if name=='maomi':args+=['--maomi']
        execute(dst,args,DOT,CORES)

if __name__=='__main__':
    for action in sys.argv[1:]:
        name,_,data=action.partition(':')
        for d in ([data] if data else sets):
            if name=='prepare':prepare(d)
            elif name=='http':http(d)
            elif name=='smoke':
                for e in ENGINES:
                    for m in ('crop','page'):host(d,m,e,small=True)
            elif name=='proof':
                for m in ('rec','det'):
                    for e in ENGINES:net(d,m,e,proof=True)
            elif name=='tune':
                for m in ('rec','det'):
                    for w in (1,2,4):
                        for e in ('ov','torch'):net(d,m,e,w=w,t=4//w,tune=True)
            elif name in ('crop','page','labeled','rec','det'):
                for r in range(1 if name=='labeled' else 3):
                    for e in ENGINES[r:]+ENGINES[:r]:
                        (net if name in ('rec','det') else host)(d,name,e,r)
            else:raise ValueError(name)
