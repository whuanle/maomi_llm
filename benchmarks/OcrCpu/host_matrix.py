"""Keep the file decoder, tensor layouts, DB extraction and CTC identical across CPU engines."""
import json, statistics
from run import execute,order,R,D,A,M
def host(mode,e,w,r,split):
    dst=A/('aligned-'+split)/f'{mode}-{e}-w{w}t{4//w}-r{r}'
    data='lines' if mode=='crop' else 'pages'
    manifest=order(A/'data'/f'{data}.jsonl',r)
    execute(dst,['dotnet',R/'host/Host.dll',mode,manifest,split,dst,D/'rec-static.onnx',M/'det.onnx',
                 w,4//w,e],dict(DOTNET_TieredCompilation='0',DOTNET_ReadyToRun='0',DOTNET_PROCESSOR_COUNT='4'),[2,4,6,8])
    return json.loads((dst/'summary.json').read_text())['rate']

if __name__=='__main__':
    configs={}
    for mode in ('page','crop','pixels'):
        for e in ('ort','ov'):
            values={w:host(mode,e,w,0,'tune') for w in (1,2,4)}
            configs[mode,e]=max(values,key=values.get)
    for r in range(3):
        for mode,e in list(configs)[::1 if r!=1 else -1]:
            host(mode,e,configs[mode,e],r,'test')
