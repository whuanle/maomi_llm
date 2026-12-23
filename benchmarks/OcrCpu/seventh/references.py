"""Fresh whole-page reference runs. Profile one CPU separately."""
from bench import *
from run import D

def main():
    J=DATA/'jit'
    torch_env=dict(ONEDNN_DEFAULT_FPMATH_MODE='STRICT',DNNL_DEFAULT_FPMATH_MODE='STRICT',
                   OMP_NUM_THREADS='1',MKL_NUM_THREADS='1')
    for r in range(3):
        for d in SETS:
            manifest=order(DATA/d/'pages.jsonl',r)
            for key in (['torch','ov'] if r==1 else ['ov','torch']):
                dst=ROOT/'pages'/d/f'{key}-{r}'
                if key=='ov':files=[R/'host/Host.dll',D/'rec-static.onnx',M/'det.onnx']
                else:files=[DATA/'bridge/bin/Host.dll',J/'rec.pt',J/'det.pt']
                execute(dst,['dotnet',files[0],'page',manifest,'test',dst,*files[1:],4,1,key],
                    {**DOT,**(torch_env if key=='torch' else {})},CORES)
                rows=read(dst/'rows.jsonl')
                old=read(DATA/d/'runs'/f'page-{key}-{r}'/'rows.jsonl')
                assert len(rows)==len(old) and all(x['error'] is None for x in rows)
                assert [(x['id'],x['boxes']) for x in old]==[(x['id'],x['boxes']) for x in rows]
    subprocess.run([sys.executable,B/'build.py','f7profile','--kind','profile'],check=True)
    for d in SETS:
        for key in ['f5addrp','f7profile']:
            dst=ROOT/'profiles'/d/key
            manifest=DATA/d/'profiles/pixels/sample.jsonl'
            execute(dst,['dotnet',A/key/'Runner.dll','pixels',manifest,'test',dst,M/'v4.gguf',M/'det.onnx',1,True,'v4'],
                dict(DOT,OCR_PROFILE=str(dst),DOTNET_PROCESSOR_COUNT='1'),[2])

if __name__=='__main__':main()
